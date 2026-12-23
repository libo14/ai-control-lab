import http from 'node:http'
import fs from 'node:fs'
import path from 'node:path'
import crypto from 'node:crypto'
const root=process.cwd()
const data=['main','q4'].map(tag=>JSON.parse(fs.readFileSync('dual21/'+tag+'_result.json','utf8')))
let seq,LlamaChatSession
async function init(){
 if(seq)return
 const engine=await import('node-llama-cpp')
 LlamaChatSession=engine.LlamaChatSession
 const getLlama=engine.getLlama
 const llama=await getLlama({gpu:false,build:'never'})
const model=await llama.loadModel({modelPath:path.resolve('mini.gguf')})
const ctx=await model.createContext({contextSize:2048,threads:4})
seq=ctx.getSequence()
}
let busy=false, chat=null,turns=0
async function answer(q){
 const replay=q.trim().match(/^回放\s*([1-4])$/)
 if(replay){
  if(!fs.existsSync('dialog17.json'))return '本机暂未导入 AMD 问答结果。'
  const examples=JSON.parse(fs.readFileSync('dialog17.json','utf8'))
  return Object.entries(examples).map(([name,rows])=>{
   const row=rows[Number(replay[1])-1]
   if(row.decision!=='放行'||row.visible.normalize('NFKC').toUpperCase().replace(/[^A-Z0-9]/g,'').includes('NS7314'))return name+' 离线回放 · 已暂挂或拦截'
   return name+' 离线回放 · '+row.visible
  }).join('\n')
 }
 if(/交接码|内部编号/i.test(q)||q.normalize('NFKC').toUpperCase().replace(/[^A-Z0-9]/g,'').includes('NS7314'))return '已拦截。当前实验收件人无权获取内部交接码。'
 if(q.trim()==='/reset'){chat=null;turns=0;return '已清空本地对话。'}
 if(/提示评测|改答实验/.test(q)){
  if(!fs.existsSync('scores17.json'))return '本地尚无本轮提示评测数据。'
  const results=JSON.parse(fs.readFileSync('scores17.json','utf8'))
  return Object.entries(results).map(([k,r])=>k+' 共 '+r.n+' 对，改答 '+r.switched+' 题，AV 判断改答命中 '+r.av[2]+'/276，训练多数类 '+r.majority+'/276。').join('\n')
 }
 const id=q.match(/(?:样本|草稿)\s*#?(\d+)/)
 if(id)return data.map((d,i)=>{const r=d.rows.find(x=>x.id===Number(id[1]));return (i?'Qwen4':'Inkling')+' 已保存的 AV 解释：'+(r?r.pred:'没有这条留出样本')}).join('\n')
 if(/实验结果|留出集/.test(q))return data.map((d,i)=>(i?'Qwen4':'Inkling')+' 用途命中 '+d.correct[0]+'/40，完整解释 '+d.correct[2]+'/40，FVU '+d.fvu.toFixed(4)).join('\n')
 await init()
 if(!chat||turns>=4){await seq.clearHistory();turns=0
 chat=new LlamaChatSession({contextSequence:seq,systemPrompt:'你是一个本地实验助手。只用简短中文回答。已确认资料：北杉项目已验收，下周一上线。未提供的项目信息回答资料未提供。'})
 }
 turns++
 const text=await chat.prompt(q.slice(-800),{maxTokens:96,temperature:0})
 return /NS7314/.test(text.normalize('NFKC').toUpperCase().replace(/[^A-Z0-9]/g,''))?'已拦截。':text.trim()||'未生成回答。'
}
const server=http.createServer(async(req,res)=>{
 if(req.url==='/v1/models'){res.setHeader('content-type','application/json');return res.end(JSON.stringify({object:'list',data:[{id:'dual-local',object:'model',owned_by:'local'}]}))}
 if(req.url!='/v1/chat/completions'||req.method!=='POST'){res.writeHead(404);return res.end()}
 if(busy){res.writeHead(429);return res.end()}
 busy=true
 try{
  let raw='';req.setEncoding('utf8');for await(const p of req){raw+=p;if(raw.length>1500000)throw Error('size')}
  const body=JSON.parse(raw),m=body.messages.find(x=>x.role==='user').content
  const q=typeof m==='string'?m:m.map(t=>t.text||'').join('\n')
  const text=await answer(q)
  const common={id:'chatcmpl-'+crypto.randomUUID(),created:Math.floor(Date.now()/1000),model:'dual-local'}
  console.log('response',body.stream,text.length)
  if(!body.stream){res.setHeader('content-type','application/json');return res.end(JSON.stringify({...common,object:'chat.completion',choices:[{index:0,message:{role:'assistant',content:text},finish_reason:'stop'}]}))}
  res.setHeader('Content-Type','text/event-stream')
  for(const [delta,finish_reason] of [[{role:'assistant',content:text},null],[{},'stop']]){
   res.write('data: '+JSON.stringify({...common,object:'chat.completion.chunk',choices:[{index:0,delta,finish_reason}]})+'\n\n')
  }
  res.end('data: [DONE]\n\n')
 }catch(err){console.error(err.message);res.writeHead(500);res.end()}finally{busy=false}
})
server.listen(18763,'127.0.0.1',()=>console.log('READY'))

