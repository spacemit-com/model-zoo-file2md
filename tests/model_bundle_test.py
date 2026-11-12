"""Verify both download entry points select and validate the same bundle."""
import os,subprocess,tarfile,tempfile
from pathlib import Path

root=Path(__file__).resolve().parents[1]
groups=[line.split('|') for line in (root/'cmake/File2MDModelFiles.txt').read_text().splitlines() if line and not line.startswith('#')]
with tempfile.TemporaryDirectory(prefix='file2md-model-bundle-') as temporary:
 base=Path(temporary);models=base/'models';new=base/'selected-bundle'
 env={key:value for key,value in os.environ.items() if not key.startswith('MINERU_MFR_')}
 env.update(FILE2MD_MODEL_DIR=str(models))
 def populate(mfr,quantized=True,only_mfr=False):
  for candidates in groups:
   if only_mfr and not candidates[0].startswith('@MFR@/'):continue
   candidate=candidates[0 if quantized or len(candidates)==1 else 1]
   path=Path(candidate.replace('@MFR@',str(mfr))) if candidate.startswith('@MFR@') else models/candidate
   path.parent.mkdir(parents=True,exist_ok=True);path.write_text('model fixture')
 def check(expected):
  result=subprocess.run(['bash',str(root/'scripts/download_models.sh'),'--check'],env=env,capture_output=True,text=True)
  assert (result.returncode==0)==expected,result.stderr
  script=base/'check.cmake'
  script.write_text('set(FILE2MD_MODEL_FETCH_OFF ON)\ninclude("'+(root/'cmake/FetchFile2MDModel.cmake').as_posix()+'")\n'
    'if(_file2md_missing)\nmessage(STATUS "ARTIFACTS_MISSING")\nelse()\nmessage(STATUS "ARTIFACTS_READY")\nendif()\n')
  result=subprocess.run(['cmake','-P',str(script)],env=env,capture_output=True,text=True)
  assert result.returncode==0,result.stderr
  assert ('ARTIFACTS_READY' in result.stdout)==expected,result.stdout+result.stderr
 check(False)
 old=models/'MFR/mfr_onnx/unimernet_hf_small_2503'
 populate(old);check(True)
 # The public archive ships the adaptive bundle and no longer contains the
 # legacy directory; either layout must satisfy the default selection.
 adaptive=models/'MFR/mfr_onnx/unimernet_hf_small_2503_adaptive'
 populate(adaptive);check(True)
 import shutil;shutil.rmtree(old);check(True)
 populate(old);check(True)
 env.update(MINERU_MFR_SCHEDULING='ep',MINERU_MFR_MODEL_DIR=str(new));check(False)
 populate(new,False,True);check(True)
 missing=new/'decoder_decode.onnx';missing.unlink();check(False)
 missing.write_text('model fixture');check(True)
 (new/'tokenizer.json').write_bytes(b'');check(False)
 # Exercise actual extraction too: a new archive can contain ordinary ONNX
 # files under a directory prefix rather than only the legacy dynq marker.
 archive_root=base/'archive-root'
 for candidates in groups:
  name=candidates[-1].replace('@MFR@/','MFR/mfr_onnx/unimernet_hf_small_2503/')
  path=archive_root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('model fixture')
 archive=base/'models.tar.gz'
 with tarfile.open(archive,'w:gz') as output:output.add(archive_root,arcname='PDF-Extract-Kit-onnx')
 clean_env={key:value for key,value in env.items() if not key.startswith('MINERU_MFR_')}
 clean_env['FILE2MD_MODEL_URL']=archive.as_uri()
 for entrypoint in ['bash','cmake']:
  destination=base/('download-'+entrypoint);clean_env['FILE2MD_MODEL_DIR']=str(destination)
  if entrypoint=='bash':
   command=['bash',str(root/'scripts/download_models.sh')]
  else:
   script=base/'fetch.cmake'
   script.write_text('set(FILE2MD_MODEL_FETCH_OFF OFF)\ninclude("'+(root/'cmake/FetchFile2MDModel.cmake').as_posix()+'")\n')
   command=['cmake','-P',str(script)]
  result=subprocess.run(command,env=clean_env,capture_output=True,text=True)
  assert result.returncode==0,result.stdout+result.stderr
  result=subprocess.run(['bash',str(root/'scripts/download_models.sh'),'--check'],env=clean_env,capture_output=True,text=True)
  assert result.returncode==0,result.stdout+result.stderr
print('Bash and CMake bundle selection/completeness checks passed')
