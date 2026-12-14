import argparse, json, subprocess, sys, re, os
from pathlib import Path
import numpy as np
from faster_whisper import WhisperModel
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from autoclipper.reframe import reframe_clip
from autoclipper.clip import cut_clip

def ff(*args):
    subprocess.run(["ffmpeg","-nostdin","-loglevel","error","-y",*map(str,args)],check=True)

def stamp(t):
    n=max(0,round(t*100))
    return f"{n//360000}:{n//6000%60:02}:{n//100%60:02}.{n%100:02}"

def clean(s):
    return s.replace("{","").replace("}","").replace(chr(92),"").replace("\n"," ")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("source")
    a=p.parse_args()
    out=Path("demo-output"); out.mkdir(exist_ok=True)
    work=Path("demo-work"); work.mkdir(exist_ok=True)
    src=work/"source.mp4"
    if a.source.startswith("https://drive.google.com/"):
        subprocess.run([sys.executable,"-m","gdown","--fuzzy",a.source,"-O",str(src)],check=True)
    elif a.source.startswith("https://") and not any(h in a.source for h in ("youtu.be/","youtube.com/")):
        ff("-i",a.source,"-c:v","libx264","-c:a","aac",src)
    elif a.source.startswith("https://"):
        auth = ["--cookies", os.environ["YOUTUBE_COOKIES_FILE"]] if os.environ.get("YOUTUBE_COOKIES_FILE") else []
        subprocess.run([sys.executable,"-m","yt_dlp",*auth,"--no-playlist","--retries","3","-f","bv*[height<=1080]+ba/b[height<=1080]","--merge-output-format","mp4","--remux-video","mp4","-o",str(src),a.source],check=True)
    else:
        ff("-i",a.source,"-c:v","libx264","-c:a","aac",src)
    ff("-i",src,"-vn","-ac","1","-ar","16000",work/"audio.wav")
    model=WhisperModel("small",device="cpu",compute_type="int8")
    segments,info=model.transcribe(str(work/"audio.wav"),word_timestamps=True,vad_filter=True)
    seg=list(segments)
    words=[w for s in seg for w in (s.words or [])]
    import wave
    with wave.open(str(work/"audio.wav")) as f:
        samples=np.frombuffer(f.readframes(f.getnframes()),dtype=np.int16).astype(np.float32)/32768
    candidates=[]
    for i,s in enumerate(seg):
        for j in range(i,len(seg)):
            end=seg[j].end; dur=end-s.start
            if dur>55: break
            if dur<20: continue
            txt=" ".join(x.text.strip() for x in seg[i:j+1])
            audio=samples[int(s.start*16000):int(end*16000)]
            energy=float(np.sqrt(np.mean(audio**2))) if len(audio) else 0
            score=len(set(txt.lower().split()))/dur+2*energy+0.25*txt.count("?")
            candidates.append((score,s.start,end,txt,s.text.strip()))
    chosen=[]
    for c in sorted(candidates,reverse=True):
        if all(c[2]<=x[1] or c[1]>=x[2] for x in chosen):
            chosen.append(c)
        if len(chosen)==5: break
    if len(chosen)<3: raise RuntimeError("Fewer than three nonoverlapping speech clips available")
    report=[]
    for i,(score,start,end,txt,hook) in enumerate(chosen,1):
        raw=work/f"raw{i}.mp4"; vertical=work/f"vertical{i}.mp4"
        cut_clip(str(src),start,end,str(raw))
        if not reframe_clip(str(raw),str(vertical),use_yolo=False):
            raise RuntimeError("Face reframe failed")
        ass=work/f"clip{i}.ass"
        header="""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Caption,Noto Sans,72,&H0000FFFF,&H00FFFFFF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,5,0,2,70,70,330,1
Style: Hook,Noto Sans,64,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,5,0,8,80,80,180,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
        lines=[f"Dialogue: 0,0:00:00.00,0:00:03.00,Hook,,0,0,0,,{clean(' '.join(hook.split()[:10]))}"]
        for w in words:
            if w.end>start and w.start<end:
                x=max(0,w.start-start); y=min(end-start,w.end-start)
                if y>x: lines.append(f"Dialogue: 0,{stamp(x)},{stamp(y)},Caption,,0,0,0,,{clean(w.word.strip())}")
        ass.write_text(header+"\n".join(lines)+"\n",encoding="utf-8")
        dest=out/f"clip{i}.mp4"
        ff("-i",vertical,"-vf",f"scale=1080:1920,setsar=1,ass={ass}","-c:v","libx264","-preset","fast","-crf","20","-c:a","aac","-b:a","192k","-movflags","+faststart",dest)
        probe=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_streams","-show_format","-of","json",str(dest)]))
        v=next(s for s in probe["streams"] if s["codec_type"]=="video")
        assert (v["width"],v["height"])==(1080,1920)
        assert any(s["codec_type"]=="audio" for s in probe["streams"])
        report.append(dict(file=dest.name,start=start,end=end,score=score,hook=hook,transcript=txt))
        (out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=="__main__": main()
