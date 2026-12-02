import hashlib,json,shutil,subprocess,sys,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from swe_study.audit import Run
from swe_study.common import sha256_file,write_json
from swe_study.storage import StorageGuard

snapshot=ROOT/'artifacts/nersc/nersc-20261129T014403Z'
prefix=Path('checkpoints/cloud/qwen-1.5b-32k-61871419')
pointer=(snapshot/'payload.tar.part-00000').read_text()
oid=next(line.split('sha256:')[1] for line in pointer.splitlines() if line.startswith('oid '))
blob=ROOT/'.git/lfs/objects'/oid[:2]/oid[2:4]/oid
with Run('local_trained_adapter_restore',{'snapshot':str(snapshot.relative_to(ROOT)),'adapter':str(prefix)}) as run:
    (run.path/'driver.py').write_text(Path(__file__).read_text())
    StorageGuard().check(200*10**6)
    if not blob.is_file():raise FileNotFoundError('Fetch the first snapshot part with Git LFS first')
    assert blob.stat().st_size==1073741824 and sha256_file(blob)==oid
    sums=dict((line.split('  ',1)[1],line.split('  ',1)[0]) for line in (snapshot/'SHA256SUMS').read_text().splitlines())
    # Use original Git blob bytes: Windows autocrlf changes the checked-out
    # manifest's newlines, but cannot change the archived file checksums.
    manifest=subprocess.check_output(['git','show','5a10c8f58708ef212e679689f20abb441ee988fb:'+str((snapshot/'FILES.sha256').relative_to(ROOT))],cwd=ROOT)
    assert hashlib.sha256(manifest).hexdigest()==sums['FILES.sha256']
    expected={name:digest for digest,name in (line.split('  ',1) for line in manifest.decode().splitlines()) if Path(name).parent==prefix}
    missing=set(expected);restored=[]
    with tarfile.open(blob,mode='r:') as archive:
        for member in archive:
            if member.name not in missing:continue
            assert member.isfile()
            target=ROOT/member.name
            if target.exists():
                assert sha256_file(target)==expected[member.name], 'Existing adapter file differs; preserved'
            else:
                target.parent.mkdir(parents=True,exist_ok=True)
                temporary=target.with_name(target.name+'.restore-tmp')
                with archive.extractfile(member) as source,temporary.open('xb') as destination:
                    shutil.copyfileobj(source,destination,8*1024**2)
                assert sha256_file(temporary)==expected[member.name]
                temporary.replace(target)
            restored.append({'path':member.name,'bytes':member.size,'sha256':expected[member.name]})
            missing.remove(member.name)
            if not missing:break
    assert not missing,missing
    assert sha256_file(ROOT/prefix/'adapter_model.safetensors')=='bb291c3a3fbbabaeba7e8f862f58a5865937738b1b97324a9a82c49225acdf2f'
    report={'passed':True,'archive_part_sha256':oid,'files':restored,'scope':'Only top-level final 1.5B adapter files restored; base model is the existing pinned local snapshot'}
    write_json(run.path/'validation.json',report)
    print('Restored and verified',len(restored),'final adapter files;',sum(row['bytes'] for row in restored),'bytes')
