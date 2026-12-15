#!/bin/bash
# 10Eros-Max v1.0 ref2va_orthfix (own fp8) vs Pika, same seed 42, 864x480 5 s, through h3-compare.py (fresh model load
# per run). Scenes: dog = default beach prompt, talk = two people + speech, dance = fast body motion, flf = first + last
# frame, ref = fox reference picture. Usage: eros-ab.sh base|eros. Clips land in ~/eros-max/clips/<scene>_<variant>.mp4.
P=~/ComfyUI/venv/bin/python; D=~/eros-max; export MW=$D/make-workflows.py; V=$1
mkdir -p $D/clips
one() {  # scene mode
  r=$($P $D/h3-compare.py $V $2 42 2>&1 | tail -1); echo "$1 $r"
  f=$(echo "$r" | sed -n 's/.*"video": "\([^"]*\)".*/\1/p'); [ -f "$f" ] && cp "$f" $D/clips/$1_$V.mp4
}
one dog t2v
PROMPT='Realistic cinematic look. In a small sunlit kitchen, a grey-haired woman in a green cardigan pours tea and looks at a tall man in a blue shirt leaning on the counter. She says warmly: "You came back sooner than I thought." He smiles and answers: "I missed your tea." Static medium shot. Audio: pouring tea, quiet room tone, their voices. No subtitles.' one talk t2v
PROMPT='Realistic cinematic look. A dancer in a red jacket and black trousers spins across an empty warehouse floor, drops low, then leaps and lands facing the camera, jacket flaring. The camera circles around the dancer. Audio: rhythmic drums, sneakers squeaking on concrete.' one dance t2v
one flf flf
one ref ref
echo "ALL DONE $V"
