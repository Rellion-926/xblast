import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct


def digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            checksum.update(block)
    return checksum.hexdigest()


def transform(source, destination, name, factor=128):
    destination.mkdir(parents=True, exist_ok=True)
    graph = source / (name + '.graph')
    lines = [line.split() for line in graph.read_text().splitlines()]
    entries = {line[1]: line for line in lines}

    def operands(node):
        assert node[0] == 'node'
        start = 5 + int(node[4])
        return node[start + 1:start + 1 + int(node[start])]

    def replace_operand(node, before, after):
        start = 6 + int(node[4])
        for index in range(start, start + int(node[start - 1])):
            if node[index] == before:
                node[index] = after

    additions, changes = {}, []
    shutil.copyfile(source / 'weights.bin', destination / 'weights.bin')
    with (destination / 'weights.bin').open('r+b') as weights:
        weights.seek(0, 2)
        factor_offset = weights.tell()
        weights.write(struct.pack('<e', factor))
        for final in lines:
            if final[0] != 'node' or final[2] != 'ElementWiseMultiply':
                continue
            final_inputs = operands(final)
            if not final_inputs[-1].endswith('_linear_attn_norm_weight'):
                continue
            normalized = entries[final_inputs[0]]
            feature, inverse_name = operands(normalized)
            inverse = entries[inverse_name]
            assert inverse[2] == 'ElementWiseRsqrt'
            addition = entries[operands(inverse)[0]]
            assert addition[2] == 'ElementWiseAdd'
            reduction_name, epsilon_name = operands(addition)
            reduction = entries[reduction_name]
            assert reduction[2] == 'ReduceSum'
            square = entries[operands(reduction)[0]]
            assert square[2] == 'ElementWiseMultiply' and len(set(operands(square))) == 1
            scaled = entries[operands(square)[0]]
            assert scaled[2] == 'ElementWiseMultiply' and operands(scaled)[0] == feature
            epsilon = entries[epsilon_name]
            assert epsilon[0] == 'weight' and epsilon[-1] == '2'
            weights.seek(int(epsilon[-2]))
            original_epsilon = struct.unpack('<e', weights.read(2))[0]
            weights.seek(0, 2)
            epsilon_offset = weights.tell()
            weights.write(struct.pack('<e', original_epsilon * factor * factor / int(final[4 + int(final[4])])))
            weights.seek(0, 2)
            zero_offset = weights.tell()
            weights.write(struct.pack('<e', 0))
            prefix = 'stable_' + final[1]
            factor_name, stable_feature, stable_epsilon = prefix + '_factor', prefix + '_input', prefix + '_eps'
            zero_name, stable_square = prefix + '_zero', prefix + '_squares'
            rank = int(final[4])
            shape = ' '.join(final[4:5 + rank])
            additions[scaled[1]] = [
                f'weight {factor_name} 1 1 {factor_offset} 2',
                f'weight {stable_epsilon} 1 1 {epsilon_offset} 2',
                f'weight {zero_name} 1 1 {zero_offset} 2',
                f'node {stable_feature} ElementWiseMultiply 0 {shape} 2 {feature} {factor_name} 0']
            additions[reduction[1]] = [
                f'node {stable_square} ElementWiseAdd 0 {shape} 2 {square[1]} {stable_epsilon} 0']
            replace_operand(scaled, feature, stable_feature)
            replace_operand(normalized, feature, stable_feature)
            replace_operand(reduction, square[1], stable_square)
            replace_operand(addition, epsilon_name, zero_name)
            changes.append({'output': final[1], 'input': feature, 'scale': factor,
                            'original_epsilon': original_epsilon, 'scaled_epsilon': original_epsilon * factor * factor,
                            'epsilon_before_reduction': True})
    assert changes, 'No GDN output normalization found'
    output = []
    for line in lines:
        output.extend(additions.get(line[1], []))
        output.append(' '.join(line))
    (destination / (name + '.graph')).write_text('\n'.join(output) + '\n')
    (destination / 'graphs.txt').write_text(name + '\n')
    record = {'source': str(source), 'source_graph_sha256': digest(graph),
              'source_weights_sha256': digest(source / 'weights.bin'),
              'graph_sha256': digest(destination / (name + '.graph')),
              'weights_sha256': digest(destination / 'weights.bin'), 'changes': changes}
    (destination / 'normalization-fix.json').write_text(json.dumps(record, indent=2) + '\n')
    print('STABILIZED', name, len(changes), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--name', default='mtp_layer')
    args = parser.parse_args()
    transform(args.source, args.destination, args.name)


if __name__ == '__main__':
    main()
