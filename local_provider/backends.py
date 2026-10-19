"""Small shared selectors for the two supported engine profile formats."""


def engine_kind(profile):
    kind = profile.get('engineType', 'ninfer')
    if kind not in ('ninfer', 'llama.cpp'):
        raise ValueError('Unsupported engine type')
    return kind


def model_id(profile):
    flag = '--alias' if engine_kind(profile) == 'llama.cpp' else '--model-id'
    value = profile['parameters'].get(flag)
    if not isinstance(value, str) or not value:
        raise ValueError('Model id must be a nonempty string')
    return value


def context_size(profile):
    flag = '--ctx-size' if engine_kind(profile) == 'llama.cpp' else '--max-context'
    value = profile['parameters'].get(flag)
    if not isinstance(value, str) or not value.isascii() or not value.isdigit() or not 0 < int(value) <= 2147483647:
        raise ValueError('Profile must specify one positive integer context capacity')
    return int(value)
