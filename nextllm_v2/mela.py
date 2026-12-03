"""MELA CLI: explicit tools plus gated NEXT LLM conversation and session history."""
import argparse,ast,json,math,operator,os,tempfile
from pathlib import Path
import torch
from config import ModelConfig
from model import NEXTModel
from inference import generate_tokens
from . import bundles
from .planning import ROOT,read_json
from .registry import active_release
from .tokenization import chat_prefix

class Tools:
    def __init__(self,root):self.root=Path(root).resolve()
    def path(self,name):
        raw=Path(name)
        if raw.is_absolute() or '..' in raw.parts:raise ValueError('Use a relative path inside the tool workspace')
        result=(self.root/raw).resolve()
        if not result.is_relative_to(self.root) or result==self.root:raise ValueError('Path escapes tool workspace')
        return result
    def read(self,name):
        p=self.path(name)
        if not p.is_file() or p.stat().st_size>65536:raise ValueError('Read requires a text file up to 64 KiB')
        return p.read_text(encoding='utf-8')
    def write(self,name,text,*,confirmed=False):
        if not confirmed:raise ValueError('Writing requires the explicit --confirm-write option')
        p=self.path(name)
        if len(text.encode())>65536:raise ValueError('Write exceeds 64 KiB')
        p.parent.mkdir(parents=True,exist_ok=True)
        # Exclusive creation preserves existing files. Model output never invokes this method.
        with open(p,'x',encoding='utf-8') as stream:stream.write(text)
        return str(p)
    @staticmethod
    def calc(expression):
        if len(expression)>256:raise ValueError('Expression too long')
        tree=ast.parse(expression,mode='eval')
        if sum(1 for _ in ast.walk(tree))>64:raise ValueError('Expression too complex')
        ops={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv,ast.FloorDiv:operator.floordiv,ast.Mod:operator.mod}
        def visit(node):
            if isinstance(node,ast.Constant) and type(node.value) in [int,float]:value=node.value
            elif isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.UAdd,ast.USub)):
                value=visit(node.operand)*(1 if isinstance(node.op,ast.UAdd) else -1)
            elif isinstance(node,ast.BinOp) and type(node.op) in ops:value=ops[type(node.op)](visit(node.left),visit(node.right))
            else:raise ValueError('Only arithmetic + - * / // % and parentheses are allowed')
            if abs(value)>1e100 or not math.isfinite(value):raise ValueError('Result outside numeric limits')
            return value
        return visit(tree.body)

def bounded_messages(tokenizer,history,user,context,new_tokens,system):
    if not user.strip():raise ValueError('Empty user message')
    messages=[{'role':'system','content':system}]+list(history)+[{'role':'user','content':user}]
    if new_tokens<1 or new_tokens>=context:raise ValueError('Invalid generation budget')
    while len(chat_prefix(tokenizer,messages))+new_tokens>context and len(messages)>2:
        if len(messages)<4 or messages[1]['role']!='user' or messages[2]['role']!='assistant':raise ValueError('Session history must consist of complete turns')
        del messages[1:3]
    if len(chat_prefix(tokenizer,messages))+new_tokens>context:raise ValueError('Current input exceeds context; split the document explicitly')
    return messages

def chat(prompt,session_path,registry='configs/v2/registry.json',max_new_tokens=256,num_beams=1,length_penalty=1.0):
    release=active_release(registry);saved,tok=bundles.read(release['checkpoint'])
    history=[];session=Path(session_path)
    if session.exists():
        state=read_json(session)
        if state['checkpoint_sha256']!=release['checkpoint_sha256']:raise ValueError('Session belongs to another model version')
        history=state['messages']
        if len(history)%2 or any(m.get('role')!=('user' if i%2==0 else 'assistant') or not isinstance(m.get('content'),str) for i,m in enumerate(history)):
            raise ValueError('Invalid session history')
    messages=bounded_messages(tok,history,prompt,saved['config']['max_seq_len'],max_new_tokens,Path('configs/v2/mela-system.txt').read_text())
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model=NEXTModel(ModelConfig(**saved['config'])).to(device);model.load_state_dict(saved['model_state_dict']);model.eval()
    prefix=chat_prefix(tok,messages)
    ids=generate_tokens(model,prefix,max_new_tokens,temperature=.7,top_k=40,top_p=.9,eos_id=tok.eos_id,device=device,num_beams=num_beams,length_penalty=length_penalty)
    answer=tok.decode(ids[len(prefix):],skip_special_tokens=True)
    state={'checkpoint_sha256':release['checkpoint_sha256'],'messages':messages[1:]+[{'role':'assistant','content':answer}]}
    session.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(dir=session.parent,prefix='.session-',suffix='.tmp')
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as stream:json.dump(state,stream,ensure_ascii=False);stream.flush();os.fsync(stream.fileno())
        os.replace(name,session)
    finally:
        if os.path.exists(name):os.unlink(name)
    return answer

def main():
    p=argparse.ArgumentParser();p.add_argument('--tool-root',default='mela-workspace');sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('calc');a.add_argument('expression')
    a=sub.add_parser('read');a.add_argument('path')
    a=sub.add_parser('write');a.add_argument('path');a.add_argument('text');a.add_argument('--confirm-write',action='store_true')
    a=sub.add_parser('chat');a.add_argument('prompt');a.add_argument('--session',default='runs/mela/session.json');a.add_argument('--num-beams',type=int,default=1);a.add_argument('--length-penalty',type=float,default=1.0)
    sub.add_parser('status')
    args=p.parse_args();os.chdir(ROOT);tools=Tools(args.tool_root)
    try:
        if args.command=='calc':print(tools.calc(args.expression))
        elif args.command=='read':print(tools.read(args.path))
        elif args.command=='write':print(tools.write(args.path,args.text,confirmed=args.confirm_write))
        elif args.command=='chat':print(chat(args.prompt,args.session,num_beams=args.num_beams,length_penalty=args.length_penalty))
        else:print(json.dumps(read_json('configs/v2/registry.json'),ensure_ascii=False,indent=2))
    except (ValueError,RuntimeError,OSError,SyntaxError,ZeroDivisionError) as error:p.exit(2,str(error)+'\n')
if __name__=='__main__':main()
