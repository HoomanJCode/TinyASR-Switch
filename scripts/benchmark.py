"""Reproduce the exploratory Persian/English comparison using the en-fa pack."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT/".fixtures"
RESULTS = ROOT/".results"
MODEL = ROOT/".deps/tinyasr/models/en-fa.tzf"
DEVELOPMENT = [0,1,2,3,4,5,92,97,155,160,161,162]
VALIDATION = [6,7,8,9,10,11,163,164,165,280,281,285]
BASE = "https://huggingface.co/datasets/Perle-ai/ASR_Code_Switch/resolve/main/data/persian_english"

def words(text):
    text = unicodedata.normalize("NFKC", text.lower()).replace("ي","ی").replace("ك","ک").replace("\u200c"," ")
    return "".join(" " if unicodedata.category(c).startswith(("P","S")) else c
                   for c in text if not unicodedata.category(c).startswith("M")).split()

def edits(a, b):
    row = list(range(len(b)+1))
    for i,x in enumerate(a,1):
        nextrow=[i]
        for j,y in enumerate(b,1):
            nextrow.append(min(row[j]+1,nextrow[-1]+1,row[j-1]+(x!=y)))
        row=nextrow
    return row[-1]

def english(text):
    return Counter(re.findall(r"[a-z]+", text.lower()))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download",action="store_true",help="Fetch public benchmark audio locally")
    parser.add_argument("--validation",action="store_true",help="Use the second set of twelve recordings")
    args=parser.parse_args()
    if not MODEL.is_file():
        parser.error("This benchmark requires en-fa. Run bash scripts/setup.sh")
    indices=VALIDATION if args.validation else DEVELOPMENT
    FIXTURES.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    if args.download:
        subprocess.run(["curl","-fsSL","--max-time","60",BASE+"/metadata.jsonl","-o",str(FIXTURES/"perle.jsonl")],check=True)
    metadata = (FIXTURES/"perle.jsonl").read_bytes()
    if hashlib.sha256(metadata).hexdigest() != "84eb8450a23d81229b6f24c99b452f0ff91b83a4db057111e1c3688316d93894":
        raise RuntimeError("Benchmark metadata changed; verify dataset revision before comparing results")
    rows=[json.loads(line) for line in metadata.decode().splitlines()]
    summary=[]
    for i in indices:
        row=rows[i]
        wav=FIXTURES/f"{i:03d}.wav"
        if args.download and not wav.exists():
            name=row["file_name"]
            if not re.fullmatch(r"audio/[0-9a-f-]+\.mp3",name):
                raise ValueError(f"Unexpected audio file name: {name}")
            mp3=wav.with_suffix(".mp3")
            subprocess.run(["curl","-fsSL","--retry","1","--max-time","60",BASE+"/"+name,"-o",str(mp3)],check=True)
            subprocess.run(["ffmpeg","-v","error","-y","-i",str(mp3),"-ar","16000","-ac","1","-c:a","pcm_s16le",str(wav)],check=True)
        reference=row["transcript"]
        ref_words=words(reference)
        print(f"\n{i}: {reference}",flush=True)
        for mode in ("baseline","switch"):
            start=time.monotonic()
            result=json.loads(subprocess.check_output([sys.executable,str(ROOT/"tinyasr_switch.py"),
                 str(wav),"--json","--mode",mode,"--languages","fa,en","--model",str(MODEL)],text=True))
            elapsed=time.monotonic()-start
            result["seconds"]=elapsed
            (RESULTS/f"{i:03d}-{mode}.json").write_text(json.dumps(result,ensure_ascii=False,indent=2))
            correct=sum((english(reference)&english(result["text"])).values())
            summary.append({"index":i,"mode":mode,"reference_words":len(ref_words),
                            "edit_distance":edits(ref_words,words(result["text"])),
                            "english_ref":sum(english(reference).values()),"english_matched":correct,
                            "seconds":elapsed,"languages":[s["language"] for s in result["segments"]]})
            print(mode, result["text"],flush=True)
    (RESULTS/("validation-summary.json" if args.validation else "summary.json")).write_text(json.dumps(summary,indent=2))
    for name,ids in [("short",indices[:6]),("long",indices[6:]),("all",indices)]:
        for mode in ("baseline","switch"):
            items=[r for r in summary if r["index"] in ids and r["mode"]==mode]
            wer=100*sum(r["edit_distance"] for r in items)/sum(r["reference_words"] for r in items)
            matches=sum(r["english_matched"] for r in items)
            total=sum(r["english_ref"] for r in items)
            print(name,mode,f"WER {wer:.1f}%; English token matches {matches}/{total}; {sum(r['seconds'] for r in items):.1f}s")

if __name__=="__main__":
    main()
