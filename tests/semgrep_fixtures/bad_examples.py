def bad_defaults(items=[]):
    items.append(1)
    return items


def check_length(observation):
    if len(observation) > 4000:
        return observation[:4000]
    return observation


def log_status(status):
    print(status)
