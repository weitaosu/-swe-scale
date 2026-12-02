import json,re,sys,time,gc
from pathlib import Path
from contextlib import nullcontext
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from swe_study.audit import Run,versions
from swe_study.common import write_json,sha256_file
from swe_study.training import load_model
from swe_study.data import text_content
from swe_study.context_window import fit_history

audit=ROOT/'results/zero_score_training_audit/20261130T000159-39ad04bf'
adapter='checkpoints/cloud/qwen-1.5b-32k-61871419'
with Run('zero_score_model_diagnostic',{'adapter':adapter,'scope':'Controlled diagnostic generations and teacher-forced losses; no benchmark score or ledger changes'}) as run:
    (run.path/'driver.py').write_text(Path(__file__).read_text())
    import torch
    model,tok=load_model('models/Qwen2.5-Coder-1.5B-Instruct','nf4',adapter);model.eval();model.config.use_cache=True
    assert sha256_file(ROOT/adapter/'adapter_model.safetensors')=='bb291c3a3fbbabaeba7e8f862f58a5865937738b1b97324a9a82c49225acdf2f'
    params={n:p for n,p in model.named_parameters() if 'lora_' in n}
    write_json(run.path/'adapter_state.json',{'active_adapters':model.active_adapters,'tensor_count':len(params),
               'nonzero_lora_b_tensors':sum(bool(torch.count_nonzero(p).item()) for n,p in params.items() if 'lora_B' in n),'versions':versions()})
    train_system=(audit/'training_system.txt').read_text();runtime_system=(audit/'inference_system.txt').read_text()
    source=ROOT/'results/local_trained_adapter_server/20261129T233905-dcc276ee/events.jsonl'
    events=[json.loads(l) for l in source.read_text().splitlines()]
    first=next(e for e in events if e['event']=='completion' and e['condition']=='adapter')
    user=text_content(first['request']['messages'][1]['content'])
    marker='--------------------- START OF NEW TASK DESCRIPTION ---------------------'
    end='--------------------- END OF NEW TASK DESCRIPTION ---------------------'
    icl=user.split(marker)[0]+marker+'\n\n';suffix='\n'+end+user.split(end,1)[1]
    write_json(run.path/'prompt_components.json',{'icl_tokens':len(tok.encode(icl,add_special_tokens=False)),
               'training_system_tokens':len(tok.encode(train_system,add_special_tokens=False)),
               'runtime_system_tokens':len(tok.encode(runtime_system,add_special_tokens=False))})
    all_results=[]
    def prompt_of(messages,tools=None):return tok.apply_chat_template(messages,tools=tools,tokenize=False,add_generation_prompt=True)
    def generate(label,messages,condition,tools=None,cap=768,reference=None):
        prompt=prompt_of(messages,tools);ids=tok(prompt,add_special_tokens=False,return_tensors='pt').to('cuda')
        count=ids['input_ids'].shape[1]
        if count+cap>8192:raise ValueError('Diagnostic context over 8192: '+label)
        torch.cuda.synchronize();started=time.monotonic()
        with (model.disable_adapter() if condition=='base' else nullcontext()),torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            output=model.generate(**ids,max_new_tokens=cap,do_sample=False,pad_token_id=tok.pad_token_id,stop_strings=['</function'],tokenizer=tok)
        raw=tok.decode(output[0,count:],skip_special_tokens=True)
        result={'label':label,'condition':condition,'prompt_tokens':count,'generated_tokens':output.shape[1]-count,
                'seconds':time.monotonic()-started,'raw':raw,'function':re.findall(r'<function=([^>]+)>',raw),
                'editor_command':re.findall(r'<parameter=command>(.*?)</parameter>',raw,re.S)}
        if reference:
            # Score precisely the target continuation after the rendered assistant prefix.
            full=tok(prompt+reference,add_special_tokens=False,return_tensors='pt').to('cuda')
            prefix_ids=tok.encode(prompt,add_special_tokens=False)
            assert full['input_ids'][0,:count].tolist()==prefix_ids
            targets=full['input_ids'][:,count:];positions=torch.arange(count-1,full['input_ids'].shape[1]-1,device='cuda')
            with (model.disable_adapter() if condition=='base' else nullcontext()),torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                logits=model(**full,use_cache=False,logits_to_keep=positions).logits
                total=0.0
                for start in range(0,targets.shape[1],64):
                    total+=float(torch.nn.functional.cross_entropy(logits[:,start:start+64].float().reshape(-1,logits.shape[-1]),targets[:,start:start+64].reshape(-1),reduction='sum'))
            result['reference_target_tokens']=targets.shape[1];result['reference_nll']=total/targets.numel()
            del full,targets,positions,logits
        all_results.append(result);run.event('diagnostic_generation',**result)
        print(label,condition,'tokens',result['generated_tokens'],'command',result['editor_command'],'nll',result.get('reference_nll'),flush=True)
        del ids,output;gc.collect();torch.cuda.empty_cache()
    # Three known training edit transitions from different tasks, selected before generation.
    fixtures=json.loads((audit/'edit_fixtures.json').read_text());chosen=[];seen=set()
    for fixture in fixtures:
        if fixture['task'] not in seen:chosen.append(fixture);seen.add(fixture['task'])
    for index,fixture in enumerate(chosen):
        for treatment in ('training_prompt','runtime_system_only','runtime_with_example','runtime_example_windowed'):
            messages=[dict(m) for m in fixture['messages']]
            if treatment!='training_prompt':messages[0]['content']=runtime_system
            if treatment in ('runtime_with_example','runtime_example_windowed'):
                first_user=next(m for m in messages if m['role']=='user')
                first_user['content']=icl+first_user['content']+suffix
            if treatment=='runtime_example_windowed':
                issue=next(m['content'] for m in fixture['messages'] if m['role']=='user')
                messages,window=fit_history(messages,fixture['tools'],tok,6144,issue)
                write_json(run.path/('fixture_'+str(index)+'_window.json'),window)
            for condition in ('base','adapter'):
                generate('training_edit_'+str(index)+'/'+treatment,messages,condition,fixture['tools'],reference=fixture['target'])
    # Exact small edit calibration. These are synthetic diagnostics, not benchmark tasks.
    mini='''<uploaded_files>\n/workspace/diagnostic\n</uploaded_files>\nFix /workspace/diagnostic/example.py. Its add(a, b) function incorrectly subtracts. Change a - b to a + b. The full file has already been read in the preceding tool result. Make the edit now using str_replace_editor. Do not inspect unrelated files. This is a one-file diagnostic, with no test changes needed.'''
    viewed='<function=str_replace_editor>\n<parameter=command>view</parameter>\n<parameter=path>/workspace/diagnostic/example.py</parameter>\n</function>'
    observation="EXECUTION RESULT of [str_replace_editor]:\nHere's the result of running `cat -n` on /workspace/diagnostic/example.py:\n     1  def add(a, b):\n     2      return a - b\n"
    for treatment in ('training_prompt','runtime_system_only','runtime_with_example'):
        messages=[{'role':'system','content':train_system if treatment=='training_prompt' else runtime_system},
                  {'role':'user','content':icl+mini+suffix if treatment=='runtime_with_example' else mini},
                  {'role':'assistant','content':viewed},{'role':'user','content':observation}]
        for condition in ('base','adapter'):generate('simple_edit/'+treatment,messages,condition,cap=512)
    write_json(run.path/'validation.json',{'results':all_results,'scope':'Controlled diagnostic; not issue resolution or benchmark reruns',
               'model_peak_allocated_bytes':torch.cuda.max_memory_allocated(),'adapter_sha256':sha256_file(ROOT/adapter/'adapter_model.safetensors')})
