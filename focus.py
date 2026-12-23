"""Print a focused view of the current sources. Does not import torch or the simulator."""
import argparse
import ast
import json
from pathlib import Path
import zipfile

root = Path(__file__).resolve().parent
topics = {
    'model': {'train_policy': 'Policy EmbeddingPolicy init_value_net PolicyWithBaseline EmbeddingPolicyWithBaseline'},
    'input': {'train_policy': 'input_parts inputs policy_inputs _h2_moves', 'action_context': 'action_context resolve_action'},
    'loss': {'gpu_train': 'flat_log_probs_and_entropy _backward_chunk', 'clip_stats': 'clip_model_gradients'},
    'pool': {'train_pool': 'options', 'opponent_pool': 'schedule scores collect train'},
    'cpu': {'cpu_features': 'make_scorer', 'split_logits': 'split_logits', 'worker_h2': 'parts'},
}

def extract(topic):
    chunks = []
    for module, names in topics[topic].items():
        path = root / (module + '.py')
        src = path.read_text(encoding='utf-8-sig')
        nodes = {n.name:n for n in ast.parse(src).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        for name in names.split():
            n = nodes[name]
            first = min([n.lineno]+[d.lineno for d in n.decorator_list])
            chunks.append(f'# {path.name} L{first}\n'+'\n'.join(src.splitlines()[first-1:n.end_lineno]))
    return '\n\n'.join(chunks)+'\n'

def standalone():
    # Mirror rl_api.VOCAB without importing the battle engine.
    with zipfile.ZipFile(root/'pool.zip') as archive:
        ids = {abs(json.loads(archive.read(n))['id']) for n in archive.namelist()
               if n.startswith(('cards/', 'tokens/', 'effects/')) and not n.endswith('/')}
    return ('"""Rev17 model-only snapshot. Edit train_policy.py to change training."""\n'
            'import torch\nfrom torch import nn\n\n'
            f'VOCAB_SIZE = {len(ids)+1}\n\n'+extract('model').replace('max(VOCAB.values()) + 1','VOCAB_SIZE'))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('topic', choices=topics)
    parser.add_argument('--export', type=Path, help='model のみ。新規の単体Pythonファイルへ出力')
    args = parser.parse_args()
    if args.export:
        if args.topic != 'model':
            parser.error('--export requires model')
        data = standalone()
        with args.export.open('x', encoding='utf-8') as f:
            f.write(data)
    else:
        print(extract(args.topic), end='')
