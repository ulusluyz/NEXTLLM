"""Lossless text adapters for pinned Ai2 source rows; source tokens never transfer."""
import json,re,unicodedata,hashlib
from fractions import Fraction

def digest(text):return hashlib.sha256(text.encode()).hexdigest()
def text(value):
    if not isinstance(value,str):raise ValueError('non_text')
    result=unicodedata.normalize('NFC',value.replace('\r\n','\n'))
    if not result.strip() or '\ufffd' in result or '\0' in result or '[REMOVED]' in result:raise ValueError('empty_or_corrupt_or_removed')
    if len(result)>1000000:raise ValueError('audit_record_size_limit')
    if re.search(r'\b[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}\b',result):raise ValueError('possible_contact_information')
    return result

def messages(source):
    if not isinstance(source,list) or not source:raise ValueError('missing_messages')
    result=[]
    for item in source:
        role=item.get('role');role='tool' if role=='function' else role
        if role not in ['system','user','assistant','tool']:raise ValueError('unsupported_role')
        content=item.get('content')
        structured={key:item[key] for key in ['functions','function_calls','function_call','tool_calls','tool_call_id','name'] if item.get(key) is not None}
        if structured:
            # Keep schemas, call arguments, IDs and natural text together. This is
            # training content only; neither this adapter nor MELA executes it.
            content=json.dumps({'content':content,**structured},ensure_ascii=False,sort_keys=True)
        content=text(content)
        if role=='assistant' and re.search(r"\b(?:I am|I'm|I’m)\s+(?:ChatGPT|Olmo|an? (?:OpenAI|AI2|Ai2))\b|\b(?:developed|created) by (?:OpenAI|Allen Institute|AI2)\b",content,re.I):
            raise ValueError('foreign_self_identity')
        if role=='system' and result:raise ValueError('late_system_message')
        if role=='tool' and result and result[-1]['role']=='tool':
            result[-1]['content']=json.dumps({'tool_results':[result[-1]['content'],content]},ensure_ascii=False)
        else:result.append({'role':role,'content':content})
    if not any(m['role']=='user' for m in result):raise ValueError('missing_user')
    return result

def prompt_key(chat):
    # Assistant answers and language labels cannot change the split of a prompt.
    content=[m for m in chat if m['role'] in ['system','user','tool']]
    return digest(json.dumps(content,ensure_ascii=False,sort_keys=True))

def adapt(row,stage):
    if stage in ['pretrain','midtrain','longcontext']:
        value=text(row.get('text'))
        return {'text':value,'group':digest(' '.join(value.casefold().split())),
                'source_domain':row.get('source','unknown')}
    if stage=='sft':
        chat=messages(row.get('messages'))
        if chat[-1]['role']!='assistant':raise ValueError('missing_final_assistant')
        return {'messages':chat,'group':prompt_key(chat),'domain':str(row.get('domain','unknown')),
                'source_dataset':str(row.get('source_dataset','unknown'))}
    if stage=='dpo':
        chosen,rejected=messages(row.get('chosen')),messages(row.get('rejected'))
        if chosen[-1]['role']!='assistant' or rejected[-1]['role']!='assistant':raise ValueError('missing_preference_responses')
        if chosen[:-1]!=rejected[:-1]:raise ValueError('preference_prefix_mismatch')
        if chosen[-1]['content']==rejected[-1]['content']:raise ValueError('identical_preferences')
        return {'chosen':chosen,'rejected':rejected,'group':prompt_key(chosen[:-1]),
                'preference_type':str(row.get('preference_type','unknown'))}
    if stage=='rlvr':
        prompt=text(row.get('prompt'));answer=row.get('ground_truth')
        if answer is None:answer=(row.get('reward_model') or {}).get('ground_truth')
        if isinstance(answer,list):
            if len(answer)!=1:raise ValueError('multiple_rl_targets')
            answer=answer[0]
        if not isinstance(answer,str):raise ValueError('missing_rl_ground_truth')
        return {'messages':[{'role':'user','content':prompt}], 'ground_truth':answer,
                'group':digest(prompt),'verifier':('exact_numeric' if numeric_answer(answer) is not None else 'unsupported'),
                'source_dataset':str(row.get('dataset_source','unknown'))}
    raise ValueError('unknown_stage')

def numeric_answer(value):
    if not isinstance(value,str):return None
    candidate=value.strip()
    boxed=re.fullmatch(r'\\boxed\{([^{}]+)\}',candidate)
    if boxed:candidate=boxed.group(1).strip()
    if not re.fullmatch(r'[+-]?(?:\d{1,100}(?:\.\d{1,100})?|\d{1,100}/[1-9]\d{0,99})',candidate):return None
    try:return Fraction(candidate)
    except (ValueError,ZeroDivisionError):return None

def numeric_reward(response,ground_truth):
    target=numeric_answer(ground_truth)
    if target is None:raise ValueError('Unsupported verifier; code/tests and free-form judgements are never executed as numeric rewards')
    final=response.strip().splitlines()[-1] if response.strip() else ''
    final=re.sub(r'^(?:Answer|Final answer|Cevap|Nihai yanıt|####)\s*:?\s*','',final,flags=re.I)
    result=numeric_answer(final)
    return float(result is not None and result==target)
