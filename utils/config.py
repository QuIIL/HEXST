import yaml

class ConfigNamespace:
    def __init__(self, dictionary):
        for key, value in dictionary.items():
            if isinstance(value, dict):
                value = ConfigNamespace(value)
            setattr(self, key, value)

    def __repr__(self):
        return str(self.__dict__)


def recursive_update(d, u):
    for k, v in u.items():
        if isinstance(v, dict):
            d[k] = recursive_update(d.get(k, {}), v)
        else:
            d[k] = v
    return d


def auto_cast(value):
    if isinstance(value, str):
        v = value.strip()
        try:
            if '.' in v:
                return float(v)
            return int(v)
        except:
            return value

    if isinstance(value, dict):
        return {k: auto_cast(v) for k, v in value.items()}

    if isinstance(value, list):
        return [auto_cast(v) for v in value]

    return value


def load_config(yaml_paths):
    args = {}
    for yaml_path in yaml_paths:
        if yaml_path is None:
            continue
        with open(yaml_path, 'r') as file:
            yaml_dict = yaml.safe_load(file)
            yaml_dict = auto_cast(yaml_dict)
            args = recursive_update(args, yaml_dict)

    return ConfigNamespace(args)
