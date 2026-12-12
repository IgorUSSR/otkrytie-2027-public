"""Hash-verified ZIP transport; no mounting Drive and no implicit credentials."""
from pathlib import Path
import json,zipfile,hashlib

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pack_dir(src,dest):
    src=Path(src);dest=Path(dest)
    files={str(p.relative_to(src)):digest(p) for p in sorted(src.rglob('*')) if p.is_file()}
    if 'manifest_sha256.json' in files:raise ValueError('Зарезервированное имя манифеста')
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
        for name in files:z.write(src/name,name)
        z.writestr('manifest_sha256.json',json.dumps(files,ensure_ascii=False,indent=2))
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
        for name,h in files.items():assert hashlib.sha256(z.read(name)).hexdigest()==h
    print('CHECKPOINT',dest.name,dest.stat().st_size,digest(dest),flush=True);return dest

def unpack_verified(src,dest,expected_sha,manifest='manifest_sha256.json'):
    src,dest=Path(src),Path(dest)
    if digest(src)!=expected_sha:raise ValueError('Несовпадение SHA ZIP')
    if dest.exists():raise ValueError('Нужен новый каталог')
    with zipfile.ZipFile(src) as z:
        names=z.namelist();m=json.loads(z.read(manifest))
        if len(set(names))!=len(names) or set(names)!=set(m)|{manifest}:raise ValueError('Состав ZIP отличается')
        for name,h in m.items():
            p=Path(name)
            if p.is_absolute() or '..' in p.parts or hashlib.sha256(z.read(name)).hexdigest()!=h:raise ValueError('Неверный файл '+name)
        dest.mkdir(parents=True)
        for name in m:
            p=dest/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(name))
    return dest
