import hashlib, chromadb, hdbscan, numpy as np, pandas as pd, umap
import sys
from pathlib import Path
_hub = str(Path(__file__).resolve().parents[2] / "hub")
if _hub not in sys.path:
    sys.path.insert(0, _hub)
import model_client
from config import *

class PipelineState:
 def __init__(self): self.model=self.client=self.collection=self.df=self.umap_model=self.clusterer=None; self.ready=False
 def _ensure_model(self):
  if self.model is None:self.model=model_client.MiniLM(EMBEDDING_MODEL_NAME,device='cpu')
 def _ensure_chroma(self):
  if self.client is None:self.client=chromadb.PersistentClient(path=str(CHROMA_DIR))
  if self.collection is None:self.collection=self.client.get_or_create_collection(CHROMA_COLLECTION_NAME,metadata={'hnsw:space':'cosine'})
 def _id(self,s,d,t):return hashlib.sha256(f'{s}|{d}|{t}'.encode()).hexdigest()
 def load_data(self,sample_size_per_set=None,max_per_intent=None):
  c=pd.read_csv(COLLOQUIAL_PATH).dropna(subset=['instruction']).copy()
  if max_per_intent and 'intent' in c.columns:c=c.groupby('intent',group_keys=False).apply(lambda g:g.sample(min(int(max_per_intent),len(g)),random_state=42),include_groups=False).reset_index(drop=True)
  if sample_size_per_set:c=c.sample(min(int(sample_size_per_set),len(c)),random_state=42)
  a=pd.DataFrame({'text':c.instruction.fillna('').astype(str).str.strip(),'response':c.response.fillna('').astype(str).str.strip(),'source':'colloquial','dataset':'Bitext Customer Support'})
  t=pd.read_csv(TECHNICAL_PATH).dropna(subset=['subject','body'],how='all').copy()
  if sample_size_per_set:t=t.sample(min(int(sample_size_per_set),len(t)),random_state=42)
  txt=(t.subject.fillna('').astype(str).str.strip()+' '+t.body.fillna('').astype(str).str.strip()).str.strip()
  b=pd.DataFrame({'text':txt,'response':t.technical_solution.fillna('').astype(str).str.strip(),'source':'technical','dataset':'Technical Support Tickets'})
  d=pd.concat([a,b],ignore_index=True); d=d[d.text.str.len()>0].drop_duplicates(['source','text']).reset_index(drop=True); d['chroma_id']=[self._id(x.source,x.dataset,x.text) for x in d.itertuples()]; self.df=d; return len(d)
 def ingest_into_chroma(self,force=False):
  self._ensure_chroma();self._ensure_model()
  if force:
   try:self.client.delete_collection(CHROMA_COLLECTION_NAME)
   except:pass
   self.collection=self.client.create_collection(CHROMA_COLLECTION_NAME,metadata={'hnsw:space':'cosine'})
  existing=set(self.collection.get(include=[]).get('ids',[])); idx=[i for i,r in self.df.iterrows() if r.chroma_id not in existing]
  if not idx:return 0
  texts=self.df.iloc[idx].text.tolist(); print(f'Generating embeddings for {len(texts)} rows...')
  emb=self.model.encode(texts,batch_size=64,show_progress_bar=True,convert_to_numpy=True,normalize_embeddings=True)
  for s in range(0,len(idx),500):
   ids=idx[s:s+500]; rows=self.df.iloc[ids]
   self.collection.add(ids=rows.chroma_id.tolist(),documents=rows.text.tolist(),metadatas=[{'source':r.source,'dataset':r.dataset,'response':r.response} for r in rows.itertuples()],embeddings=emb[s:s+500].tolist())
  return len(idx)
 def _load(self,emb=False):
  self._ensure_chroma(); inc=['documents','metadatas']+(['embeddings'] if emb else []); r=self.collection.get(include=inc)
  d=pd.DataFrame([{'chroma_id':i,'text':x,'response':m.get('response',''),'source':m.get('source',''),'dataset':m.get('dataset','')} for i,x,m in zip(r['ids'],r['documents'],r['metadatas'])])
  return (d,np.asarray(r['embeddings'],dtype=np.float32)) if emb else d
 def build_visualization(self,min_cluster_size=None):
  d,e=self._load(True); n=min(15,max(2,len(d)-1)); self.umap_model=umap.UMAP(n_components=2,n_neighbors=n,min_dist=.1,metric='cosine',random_state=42); xy=self.umap_model.fit_transform(e); d['umap_x']=xy[:,0];d['umap_y']=xy[:,1]
  m=min_cluster_size or max(5,min(30,len(d)//50)); self.clusterer=hdbscan.HDBSCAN(min_cluster_size=int(m),metric='euclidean',cluster_selection_method='eom'); lab=self.clusterer.fit_predict(xy);d['cluster']=lab;self.df=d;return {'n_clusters':len(set(lab)-{-1}),'noise_points':int(np.sum(lab==-1))}
 def run_all(self,sample_size_per_set=None,max_per_intent=None,min_cluster_size=None,force_reingest=False):
  self.ready=False;self.load_data(sample_size_per_set,max_per_intent);new=self.ingest_into_chroma(force_reingest);v=self.build_visualization(min_cluster_size);self.ready=True;return {'rows':len(self.df),'vectors_in_chroma':self.collection.count(),'new_vectors_added':new,'source_counts':self.df.source.value_counts().to_dict(),**v}
 def load_chroma_on_startup(self):
  try:
   self._ensure_chroma()
   if self.collection.count()==0:return False
   self.build_visualization();self.ready=True;return True
  except Exception as e:print('Startup load failed:',e);return False
 def _q(self,q):self._ensure_model();return self.model.encode([q],convert_to_numpy=True,normalize_embeddings=True)[0].astype(np.float32)
 def _res(self,r):
  return pd.DataFrame([{'chroma_id':i,'text':d,'response':m.get('response',''),'source':m.get('source',''),'dataset':m.get('dataset',''),'similarity':1-float(dist)} for i,d,m,dist in zip(r['ids'][0],r['documents'][0],r['metadatas'][0],r['distances'][0])])
 def vector_search_naive(self,q,k=5):return self._res(self.collection.query(query_embeddings=[self._q(q).tolist()],n_results=min(k,self.collection.count()),include=['documents','metadatas','distances']))
 def vector_search_filtered(self,q,k=5):
  n=int((self.df.source=='colloquial').sum());return self._res(self.collection.query(query_embeddings=[self._q(q).tolist()],n_results=min(k,n),where={'source':'colloquial'},include=['documents','metadatas','distances']))
 def build_prompt(self,r,q):
  ctx='\n\n---\n\n'.join([f'Matched text: {x.text}\nRetrieved answer: {x.response}' for x in r.itertuples()]);return f'USER QUERY:\n{q}\n\nRETRIEVED CONTEXT:\n{ctx}'
 def context_text(self,r):return '\n\n---\n\n'.join([f'Matched text: {x.text}\nRetrieved answer: {x.response}' for x in r.itertuples()])
 def find_collisions(self,top_n=15):
  d,e=self._load(True);ci=np.where(d.source.to_numpy()=='colloquial')[0];ti=np.where(d.source.to_numpy()=='technical')[0];ce=e[ci];te=e[ti];cross=ce@te.T;same=ce@ce.T;np.fill_diagonal(same,-np.inf);rows=[]
  for j,di in enumerate(ci):
   a=int(np.argmax(cross[j]));b=int(np.argmax(same[j]));ts=float(cross[j,a]);cs=float(same[j,b]);rows.append({'query':d.iloc[di].text,'closest_technical':d.iloc[ti[a]].text,'technical_similarity':ts,'closest_customer':d.iloc[ci[b]].text,'customer_similarity':cs,'margin':ts-cs})
  o=pd.DataFrame(rows).sort_values('margin',ascending=False);return o[o.margin>0].head(top_n).reset_index(drop=True),o.head(top_n).reset_index(drop=True)
state=PipelineState()
