"""Loopback-only Builder host. No model dependencies in demo mode."""
import argparse
import random
import re
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
import webbrowser

PAGE = Path(__file__).with_name('index.html')
LOCK = threading.Lock()


def concepts(text):
    chunks = re.split(
        r"\b(?:and|or|into|to|become|becomes|becoming|then|turns?|from|with|through|of|the|a|an)\b|[,;.!?→]+",
        text, flags=re.I)
    return list(dict.fromkeys(part.strip() for part in chunks if part.strip()))[:8] or ['dream']


class Pilot:
    def __init__(self, model_id):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print('Loading', model_id, 'on', self.device, flush=True)
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.net = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32
        ).to(self.device).eval()
        self.anchors = None

    def choose(self, prompt, options):
        order = list(range(len(options)))
        random.shuffle(order)
        options = [options[i] for i in order]
        letters = 'ABCDEFGH'[:len(options)]
        menu = '\n'.join(f'{a}. {b}' for a, b in zip(letters, options))
        question = prompt + '\n' + menu + '\nReply with just the best letter.'
        chat = self.tok.apply_chat_template(
            [{'role': 'user', 'content': question}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        inputs = self.tok(chat, return_tensors='pt', add_special_tokens=False).to(self.device)
        logits = self.net(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1]
        ids = [self.tok.encode(c, add_special_tokens=False)[0] for c in letters]
        probs = (logits[ids].float() / 0.7).softmax(0)
        return order[self.torch.multinomial(probs, 1).item()]

    def vector(self, phrase):
        ids = self.tok('Item: ' + phrase, return_tensors='pt').to(self.device)
        states = self.net.model(**ids, output_hidden_states=True, use_cache=False).hidden_states
        # Hidden state zero is the embedding. State 9 follows zero-based block 8.
        return states[9][0, -1].float().clone()

    def decide(self, data):
        with self.torch.inference_mode():
            goal = data['goal']
            desc = (f"You are growing {WORLDS[data['mode']]}. Intention: {goal}\n"
                    f"World: {data['global']}. Nearby: {data['sight']}. "
                    f"Recent actions, newest first: {data['recent']}.")
            if data['mode'] == 4 and data.get('bench'):
                prompt = desc + '\nPick one circuit edit to improve the measured rhythm. Keep working gates.'
                return {'edit': self.choose(prompt, data['options'])}
            direction = self.choose(desc + '\nPrefer unvisited ground toward sparse regions. Where next?', data['options'])
            desc += '\nDestination: ' + data['options'][direction]
            result = {'direction': direction}
            if data['mode'] == 3:
                phrases = concepts(goal)
                if len(phrases) > 1 and data.get('previousPhrase') in phrases:
                    phrases.remove(data['previousPhrase'])
                phrase = phrases[self.choose(desc + '\nWhich idea should grow here?', phrases)]
                if self.anchors is None:
                    self.anchors = self.torch.stack([self.vector(s) for s in
                        ('water', 'forest', 'machine', 'fire', 'flower', 'memory')])
                center = self.anchors.mean(dim=0)
                scores = self.torch.nn.functional.cosine_similarity(
                    self.anchors - center, self.vector(phrase) - center)
                result.update(word=phrase, mix=(scores * 5).softmax(0).tolist(),
                              material=int(scores.argmax().item()))
            else:
                result['material'] = self.choose(desc + '\nWhat should you place there?',
                                                 data['materials'])
            return result


WORLDS = ['a village', 'a chemical pattern', 'a woven textile',
          'a concept painting', 'an electrical pulse network']


class Handler(BaseHTTPRequestHandler):
    def send(self, code, body, kind='text/plain'):
        self.send_response(code)
        self.send_header('Content-Type', kind + '; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.split('?')[0] in ('/', '/index.html'):
            self.send(200, PAGE.read_bytes(), 'text/html')
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != '/choose':
            return self.send_error(404)
        if self.headers.get('Origin', self.server.url) != self.server.url or                 self.headers.get_content_type() != 'application/json':
            return self.send_error(403)
        if not self.server.pilot:
            return self.send(409, b'Run start.bat for Qwen, or switch to Demo and press Play.')
        try:
            length = int(self.headers.get('Content-Length', 0))
            if not 0 < length <= 8192:
                return self.send_error(413)
            data = json.loads(self.rfile.read(length))
            if any(not 1 <= len(data[key]) <= 8 for key in ('materials', 'options')):
                return self.send_error(400)
            with LOCK:
                result = self.server.pilot.decide(data)
            self.send(200, json.dumps(result).encode(), 'application/json')
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            self.send(500, str(exc).encode())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8026)
    parser.add_argument('--model', default='Qwen/Qwen3-1.7B')
    parser.add_argument('--qwen', action='store_true')
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    with ThreadingHTTPServer(('127.0.0.1', args.port), Handler) as server:
        server.url = f'http://127.0.0.1:{server.server_port}'
        server.pilot = Pilot(args.model) if args.qwen else None
        address = server.url + ('/?qwen' if args.qwen else '/')
        print(address, flush=True)
        if not args.no_browser:
            webbrowser.open(address)
        server.serve_forever()
