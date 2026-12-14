# Builder · Living landscapes

Open **index.html** directly in Chrome or Edge for a self-contained demo. No server, internet connection or Python needed. Demo follows brush keywords and a rotating recipe. Its choices are not model outputs.

## Run frozen Qwen3-1.7B on Windows

Use the Python environment that runs InnerSpace, with CUDA PyTorch already installed. In this directory run:

```bat
python3.13 -m pip install -r requirements.txt
start.bat
```

The first run downloads the model from Hugging Face if uncached. The launcher prefers python3.13, then python. To specify a local model directory or a different port, run `python server.py --qwen --model "D:\models\Qwen3-1.7B" --port 8026`. The server binds to 127.0.0.1. Open the printed address including ?qwen. For demo over HTTP run `python server.py`. Switching to Qwen requires the --qwen server. On a connection error the simulation pauses. Switch to Demo and click Play to continue.

## First flight

1. Select Word Town, click Clear and set the direction to “Plant a pine forest with a small meadow by a mill.” Try Region, then Fine. Step makes one immediate placement and pauses. Play resumes the clock.
2. Click Leave while running. The head disappears. Watch crops, tree spread, chemistry or circuit pulses. Return resumes decisions. The cloth persists without changing, and concept strokes finish growing after a short time.
3. Pick a brush and drag to intervene even while paused. PNG exports the unmarked canvas, or a single repeating textile tile. Changing tabs, clearing or resetting discards that scene and resets its goal. Export first.
4. In Electrical Garden, clear, pause, place a Clock, several Wire nodes and a Lamp. Press Leave and Play. Watch the firing count. A new clock begins a separate path. Loops contain wires, so connect a clock for sustained input. Erase disconnects removed nodes.
5. In InnerSpace try “winter forest burning city water memory”. Qwen chooses among pairs of words from the first 16 words of the goal. The last-token representation of Item: phrase after zero-based block 8 is compared with six centered anchor vectors. Softmax weights mix the procedural strokes. This is a standalone experiment inspired by [InnerSpace](https://github.com/anttiluode/InnerSpace). It doesn't replay its flight logs or load its star map.

## Division of work

Qwen scores constrained letter choices for a reachable direction and a material or phrase. It receives short text descriptions of nearby recorded placements relative to its heading, scene counters, recent actions and the goal. Chemistry also samples live concentrations and Town checks the river. No pixel vision, training, learned vestibular projector or generated code. The canvas runs procedurally between decisions. One shared head has three patch sizes, not three independent planners. Initial scenes are handcrafted. Road connections, building shapes, reaction parameters, texture motifs and electrical primitives are supplied. No claim that Qwen discovers those mechanisms or reliably follows complex prompts.

The simulation runs while this tab is active. Browsers can suspend background tabs. Closing the page loses the state. PNG is an image, not a save file.

Run `python test_model.py` after installing the dependencies for an offline random-weight Qwen3 interface check. It tests shapes and decisions, not model quality.
