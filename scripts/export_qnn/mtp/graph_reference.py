import math

import numpy as np


def parse_graph(path):
    records = []
    for line in path.read_text().splitlines():
        fields = iter(line.split())
        kind, name = next(fields), next(fields)
        record = {'kind': kind, 'name': name}
        if kind == 'node':
            record.update(operation=next(fields), external=int(next(fields)))
        rank = int(next(fields))
        record['shape'] = tuple(int(next(fields)) for dimension in range(rank))
        if kind == 'weight':
            record.update(offset=int(next(fields)), bytes=int(next(fields)))
        elif kind == 'node':
            record['inputs'] = [next(fields) for index in range(int(next(fields)))]
            parameters = {}
            for index in range(int(next(fields))):
                key, dtype = next(fields), next(fields)
                if dtype in ('U', 'I'):
                    rank = int(next(fields))
                    shape = tuple(int(next(fields)) for dimension in range(rank))
                    parameters[key] = np.array([int(next(fields)) for element in range(math.prod(shape))]).reshape(shape)
                else:
                    parameters[key] = float(next(fields)) if dtype == 'f' else int(next(fields))
            record['parameters'] = parameters
        else:
            assert kind == 'input', kind
        assert not list(fields)
        records.append(record)
    return records


def evaluate(record, tensors):
    operands = [tensors[name] for name in record['inputs']]
    operation, parameters = record['operation'], record['parameters']
    if operation == 'Reshape':
        return operands[0].reshape(record['shape'])
    if operation == 'FullyConnected':
        return operands[0] @ operands[1].T
    if operation == 'ElementWiseMultiply':
        return operands[0] * operands[1]
    if operation == 'ElementWiseAdd':
        return operands[0] + operands[1]
    if operation == 'ElementWiseSubtract':
        return operands[0] - operands[1]
    if operation == 'ElementWiseRsqrt':
        return 1 / np.sqrt(operands[0])
    if operation == 'ElementWiseExp':
        return np.exp(operands[0])
    if operation == 'ElementWiseNeuron':
        if parameters['operation'] == 6:
            return 1 / (1 + np.exp(-operands[0]))
        assert parameters['operation'] == 7
        return np.logaddexp(0, operands[0])
    if operation == 'ReduceSum':
        return operands[0].sum(axis=tuple(parameters['axes']), keepdims=bool(parameters['keep_dims']))
    if operation == 'Concat':
        return np.concatenate(operands, axis=parameters['axis'])
    if operation == 'StridedSlice':
        return operands[0][tuple(slice(*interval) for interval in parameters['ranges'])]
    if operation == 'MatMul':
        left, right = operands
        if parameters['transpose_in0']:
            left = left.swapaxes(-1, -2)
        if parameters['transpose_in1']:
            right = right.swapaxes(-1, -2)
        return left @ right
    raise ValueError(operation)
