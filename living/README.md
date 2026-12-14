# Builder · Living landscapes

Open **index.html** directly in Chrome or Edge for a self-contained demo. No server, internet connection or Python needed. Demo follows brush keywords and a rotating recipe. Its choices are not model outputs.

## Run frozen Qwen3-1.7B on Windows

Use the Python environment that runs InnerSpace, with CUDA PyTorch already installed. In this directory run:

```bat
python3.13 -m pip install -r requirements.txt
start.bat
```

The first run downloads the model from Hugging Face if uncached. The launcher prefers python3.13, then python. To specify a local model directory or a different port, run `python server.py --qwen --model "D:\models\Qwen3-1.7B" --port 8026`. The server binds to 127.0.0.1. Open the printed address including ?qwen. For demo over HTTP run `python server.py`. Switching to Qwen requires the --qwen server. On a connection error the simulation pauses. Switch to Demo and click Play to continue.

## Electrical Garden · Pulse Lab

The default Garden uses a four-slot synchronous bench. Use **Free wiring** below the canvas to switch to the old pulse sandbox. Switching resets the circuit.

- Pick half rate, alternating lamps or quarter rate in Target rhythm. The dropdown sets the scored target. Direction text adds guidance only.
- Each clock beat supplies a one. X receives the clock, Y receives clock and X, lamp A receives X and Y, and B receives Y and X. Stages run in that order. Off outputs zero. Pass and NOT use the first input. AND and XOR use both, with a missing second input treated as zero. Divide emits on every second incoming one and stores parity across beats.
- Click a gate and select its operation to edit manually. **Leave** starts from reset parity, locks out edits, and pauses after 200 ticks. Every tenth tick the bench compares both lamps with the target. Gold shows the desired pulses, mint marks correct pulses, red marks mismatches. Correct silence counts. The starting half-rate circuit scores 30/40 because B stays off and A fires every beat. Change X to Divide for 40/40.
- **Try edit** finishes the current trial, makes one edit and fast-forwards its test. **Play** runs repeated trials until a perfect score or Pause. Demo exhaustively evaluates all 20 one-edit neighbours and picks a highest scorer. It can get stuck. Qwen receives the measured patterns, current gates and eight unscored alternatives, two per slot. The simulator performs the scoring. The last trial and recent edits go back into the next prompt. There is no automatic rollback.
- This is a fixed wiring layout with a supplied divider primitive. A pass establishes agreement over 20 beats only. It does not show invention of counting or general circuit synthesis.

## First flight

1. Select Word Town, click Clear and set the direction to “Plant a pine forest with a small meadow by a mill.” Try Region, then Fine. Step makes one immediate placement and pauses. Play resumes the clock.
2. Click Leave while running. The head disappears. Watch crops, tree spread, chemistry or circuit pulses. Return resumes decisions. The cloth persists without changing, and concept strokes finish growing after a short time.
3. Pick a brush and drag to intervene even while paused. PNG exports the unmarked canvas, or a single repeating textile tile. Changing tabs, clearing or resetting discards that scene and resets its goal. Export first.
4. In Electrical Garden, choose **Free wiring**, clear, pause, place a Clock, several Wire nodes and a Lamp. Press Leave and Play. Watch the firing count. A new clock begins a separate path. Loops contain wires, so connect a clock for sustained input. Erase disconnects removed nodes.
5. In InnerSpace try “winter forest burning city water memory”. Qwen chooses among up to eight phrases split on connectors and punctuation. The previous phrase is excluded if alternatives exist. The last-token representation of Item: phrase after zero-based block 8 is compared with six centered anchor vectors. Softmax weights mix the procedural strokes. This is a standalone experiment inspired by [InnerSpace](https://github.com/anttiluode/InnerSpace). It doesn't replay its flight logs or load its star map.

## Division of work

Qwen scores constrained letter choices for a reachable direction and a material or phrase. It receives short text descriptions of nearby recorded placements relative to its heading, scene counters, recent actions and the goal. Chemistry also samples live concentrations and Town checks the river. The walking modes maintain a 64-cell circular bump. Each turn shifts it by multiples of eight cells. Its population vector drives motion and bearings. There is no learned sensation projector, pixel vision, weight training or generated code. A quadrant summary counts placement records, or samples dense colonies in Chemistry. Textile counts physical placements before repeating them. When possible, destinations within 20 pixels of the last five departure points are excluded. Other recently visited places are marked. Qwen samples shuffled menus at temperature 0.7. Repetition can still occur. The canvas runs procedurally between decisions. One shared head has three patch sizes, not three independent planners. Initial scenes are handcrafted. Road connections, building shapes, reaction parameters, texture motifs and electrical primitives are supplied. No claim that Qwen discovers those mechanisms or reliably follows complex prompts.

The simulation runs while this tab is active. Browsers can suspend background tabs. Closing the page loses the state. PNG is an image, not a save file.

Run `python test_model.py` after installing the dependencies for an offline random-weight Qwen3 interface check. It tests shapes and decisions, not model quality.
