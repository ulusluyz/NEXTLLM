"""V2 packed language data and assistant-target masking, with explicit boundaries."""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from .tokenization import message_ids

class PackedDataset(Dataset):
    def __init__(self,path,sequence_length,bos_id=2,eos_id=3):
        if sequence_length<=0:raise ValueError('Invalid sequence length')
        if bos_id==eos_id or any(type(v) is not int or v<0 for v in (bos_id,eos_id)):raise ValueError('Invalid document delimiter IDs')
        self.bos_id,self.eos_id=bos_id,eos_id
        self.tokens=np.memmap(path,dtype='<u4',mode='r')
        self.sequence_length=sequence_length
        self.count=(len(self.tokens)-1)//sequence_length
        if self.count<1:raise ValueError('Packed corpus has no full next-token window')
    def __len__(self):return self.count
    def __getitem__(self,index):
        if not 0<=index<self.count:raise IndexError(index)
        start=index*self.sequence_length
        values=torch.from_numpy(np.array(self.tokens[start:start+self.sequence_length+1],dtype=np.int64,copy=True))
        x,y=values[:-1],values[1:].clone()
        # Keep EOS prediction inside each document; do not learn arbitrary
        # transitions from the end of one document to the BOS of another.
        y[(x==self.eos_id)&(y==self.bos_id)]=-100
        return x,y

class ChatDataset(Dataset):
    def __init__(self,rows,tokenizer,max_length):
        self.examples=[]
        for row in rows:
            ids=[tokenizer.bos_id];targets=[-100]
            previous=None
            for message in row['messages']:
                role=message['role'];content=message['content']
                if not isinstance(content,str) or not content:raise ValueError('Empty chat message')
                if role=='system' and previous is not None:raise ValueError('System message must be first')
                if role=='assistant' and previous not in ['user','tool']:raise ValueError('Assistant target has no preceding input')
                if role=='tool' and previous!='assistant':raise ValueError('Tool message has no preceding assistant')
                piece=message_ids(tokenizer,role,content)+[tokenizer.eos_id]
                ids+=piece
                targets+=([-100]+piece[1:] if role=='assistant' else [-100]*len(piece))
                previous=role
            if len(ids)-1>max_length:raise ValueError('Conversation exceeds context; truncation is not implicit')
            x=torch.tensor(ids[:-1],dtype=torch.long);y=torch.tensor(targets[1:],dtype=torch.long)
            if not bool((y!=-100).any()):raise ValueError('No assistant targets')
            self.examples.append((x,y))
        if not self.examples:raise ValueError('Empty chat dataset')
    def __len__(self):return len(self.examples)
    def __getitem__(self,index):return self.examples[index]

def collate(examples,pad_id):
    length=max(len(x) for x,y in examples)
    x=torch.full((len(examples),length),pad_id,dtype=torch.long);y=torch.full_like(x,-100)
    for i,(a,b) in enumerate(examples):x[i,:len(a)]=a;y[i,:len(b)]=b
    return x,y
