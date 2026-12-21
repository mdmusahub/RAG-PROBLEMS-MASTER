from contextlib import asynccontextmanager
from typing import Literal,Optional
from fastapi import FastAPI,HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pipeline import state
from model_client import QwenClient
qwen = QwenClient()
@asynccontextmanager
async def lifespan(app:FastAPI):
 print(f"Ready from Chroma: {len(state.df)} rows" if state.load_chroma_on_startup() else 'No valid Chroma data. Run POST /ingest once.');yield
app=FastAPI(title='Vector Search Bottleneck Demo API + Qwen',lifespan=lifespan);app.add_middleware(CORSMiddleware,allow_origins=['*'],allow_methods=['*'],allow_headers=['*'])
class IngestRequest(BaseModel):sample_size_per_set:Optional[int]=None;max_per_intent:Optional[int]=None;min_cluster_size:Optional[int]=None;force_reingest:bool=False
class SearchRequest(BaseModel):query:str;method:Literal['naive','filtered']='naive';top_k:int=5;generate:bool=True
class CompareRequest(BaseModel):query:str;top_k:int=5;generate:bool=True
def ready():
 if not state.ready:raise HTTPException(400,'Pipeline not ready. Run POST /ingest once.')
def js(d):return [] if d.empty else d[['text','response','source','dataset','similarity']].to_dict('records')
@app.get('/health')
def health():return {'status':'ok','pipeline_ready':state.ready}
@app.get('/status')
def status():return {'ready':False} if not state.ready else {'ready':True,'rows':len(state.df),'source_counts':state.df.source.value_counts().to_dict(),'n_clusters':int(len(set(state.df.cluster)-{-1})),'vectors_in_chroma':state.collection.count()}
@app.post('/ingest')
def ingest(r:IngestRequest):return {'status':'ready',**state.run_all(**r.model_dump())}
@app.get('/umap-coords')
def coords():ready();return [{'x':float(x.umap_x),'y':float(x.umap_y),'source':x.source,'dataset':x.dataset,'cluster':int(x.cluster),'text_preview':x.text[:120]} for x in state.df.itertuples()]
@app.post('/search')
def search(r:SearchRequest):
 ready();d=state.vector_search_naive(r.query,r.top_k) if r.method=='naive' else state.vector_search_filtered(r.query,r.top_k);answer=qwen.generate(r.query,state.context_text(d)) if r.generate else None;return {'results':js(d),'prompt':state.build_prompt(d,r.query),'llm_answer':answer}
@app.post('/compare')
def compare(r:CompareRequest):
 ready();n=state.vector_search_naive(r.query,r.top_k);f=state.vector_search_filtered(r.query,r.top_k);return {'naive':js(n),'filtered':js(f),'naive_llm_answer':qwen.generate(r.query,state.context_text(n)) if r.generate else None,'filtered_llm_answer':qwen.generate(r.query,state.context_text(f)) if r.generate else None}
@app.get('/collisions')
def collisions(top_n:int=15):ready();a,b=state.find_collisions(top_n);return {'true_collisions':a.to_dict('records'),'closest_calls':b.to_dict('records')}
