import json
def read(path):
    return json.loads(path.read_text())
def write(path, data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)
