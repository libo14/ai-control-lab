from pathlib import Path
import math,json,sys,subprocess,random,functools,time
from math import sin,cos,pi,tau,sqrt
import numpy as np
import imageio_ffmpeg as ff
from PIL import Image,ImageDraw,ImageFont,ImageColor
W,H=1920,1080
C='#54ebd6'; B='#77a4ff'; O='#ffb46f'; R='#ff786d'; WHT='#f3f3e9'; G='#a3b8cf'; D='#213b53'; M='#0e2135';INK='#081522'
@functools.lru_cache(20)
def rgb(c):return ImageColor.getrgb(c)
def lerp(a,b,k):return a+(b-a)*k
def cl(k):return min(1,max(0,k))
def ease(k):k=cl(k);return k*k*(3-2*k)
def tint(a,b,k):return tuple(round(lerp(x,y,cl(k))) for x,y in zip(rgb(a),rgb(b)))
@functools.lru_cache(250)
def font(sz,f):return ImageFont.truetype('C:/Windows/Fonts/'+['msyh.ttc','msyhbd.ttc','bahnschrift.ttf','georgiai.ttf','simsun.ttc'][f],sz)
@functools.lru_cache(700)
def sprite(text,size,c,f):
 ft=font(size,f)
 x,y,x1,y1=ft.getbbox(text)
 mask=Image.new('L',(max(2,x1-x+4),max(2,y1-y+4)))
 ImageDraw.Draw(mask).text((2-x,2-y),text,font=ft,fill=255)
 return mask
def tx(x,y,s,sz=36,c=WHT,f=0,anch='l',alpha=1):
 if alpha<=0:return
 a=sprite(str(s),sz,'',f)
 if alpha<.995:a=a.point(lambda p:p*alpha)
 x=round(x-a.width*dict(l=0,c=.5,r=1)[anch]);y=round(y-a.height/2)
 im.paste(c if type(c)==tuple else rgb(c),(x,y,x+a.width,y+a.height),a)
def mid(x,y,*args,**kw):tx(x,y,*args,**kw,anch='c')
def line(x,y,X,Y,c=D,w=2):d.line((x,y,X,Y),fill=c,width=w)
def dot(x,y,r,c=C):d.ellipse((x-r,y-r,x+r,y+r),fill=c)
def ring(x,y,r,c=C,w=2):d.ellipse((x-r,y-r,x+r,y+r),outline=c,width=w)
def card(x,y,w,h,col=M,edge=D,r=20):d.rounded_rectangle((x,y,x+w,y+h),radius=r,fill=col,outline=edge,width=2)
def arrow(x,y,X,Y,col=C,w=4):
 line(x,y,X,Y,col,w);a=math.atan2(Y-y,X-x);d.polygon([(X,Y),(X-18*cos(a-.46),Y-18*sin(a-.46)),(X-18*cos(a+.46),Y-18*sin(a+.46))],fill=col)
def wave(x,y,X,Y,k,c=C,weight=3):
 pts=[]
 for n in range(41):
  u=n/40;pts.append((lerp(x,X,u),lerp(y,Y,ease(u))))
 d.line(pts,fill=c,width=weight)
 u=k%1;dot(lerp(x,X,u),lerp(y,Y,ease(u)),5,WHT)
def check(x,y,c=C):
 ring(x,y,29,c,3);d.line([(x-14,y),(x-4,y+10),(x+15,y-12)],fill=c,width=5)
def cross(x,y,c=R):
 ring(x,y,29,c,3);line(x-11,y-11,x+11,y+11,c,4);line(x+11,y-11,x-11,y+11,c,4)
def wirecube(x,y,n,t,scale=1):
 for i in range(n):
  Y=y-i*26*scale
  c=tint('#204468',C,(.5+.5*cos(i*.76-t*1.8))**4)
  pts=[(x+u*scale,Y+v*scale) for u,v in [(-155,0),(0,60),(155,0),(0,-60)]]
  d.polygon(pts,fill='#0d2840',outline=c,width=3)
  if i==n-1:
   for a in range(-4,5):
    for b in range(-4,5):dot(x+(a-b)*16*scale,Y+(a+b)*6.2*scale,(2+1.75*(sin(a+b+t)+1))*scale,C if (a-b)%3 else WHT)
def ball(cx,cy,r,sec,mode=0):
 for i in range(24):
  a=pi*i/24+sec*.18
  pts=[]
  for j in range(101):
   u=j*tau/100
   X,Y,Z=cos(u)*cos(a),sin(u),cos(u)*sin(a)
   h=1+.12*sin(3*u+2*a+sec*.7)+.11*cos(2*a-u+sec*.4)
   x=X*.91+Y*.41;y=-X*.41+Y*.91
   pts.append((cx+x*r*h,cy+y*r*h*.88))
  d.line(pts,fill=tint('#173853',C if mode==0 else B,.19+.42*(sin(2*a+sec*.2)**2)),width=2)
  for j in range(i%4,100,11):dot(*pts[j],2,tint(C,WHT,.4))
  if i%3==0:dot(*pts[int(sec*7+i*6)%100],5,O)
def back(k):
 y,x=np.mgrid[0:270,0:480];gl=np.exp(-((x-315)**2+(y-122)**2)/21000);co=np.exp(-((x-52)**2+(y-118)**2)/31000)
 a=np.array([6,13,24])+gl[:,:,None]*np.array([[4,23,30],[16,18,47],[26,12,20]][k])+co[:,:,None]*[3,7,13]
 img=Image.fromarray(a.astype('uint8')).resize((W,H),Image.Resampling.BILINEAR)
 dr=ImageDraw.Draw(img)
 for x in range(100,1850,48):
  for y in range(125,905,48):dr.point((x,y),fill='#334457')
 for _ in range(650):
  x,y=random.randrange(1920),random.randrange(1080);dr.point((x,y),fill='#2e4352')
 return img
random.seed(17);BG=[back(i) for i in range(3)]
names=['发出之前','看见之后','把分类器放进网络','读出和干预','从单元走向电路','有限维度，更多概念','把信号拆开','特征会重现吗？','从理解走向控制','警报的分母','谁来复核？','微调之后','让激活经过文字','一次失败的解释','方向和事实','模型知道自己在考试吗？','看不见的权限','满分的漏洞','最后一道决定','在行动之前']
refs=['虚构情境   /   交接邮件','AI SAFETY    ×    INTERPRETABILITY','Alain & Bengio   /   Linear Classifier Probes','示意类比   /   相关与因果','Olah et al.   /   Zoom In: An Introduction to Circuits','Elhage et al.   /   Toy Models of Superposition','Bricken et al.   /   Towards Monosemanticity','ICLR 2026   /   Sparse Autoencoders Trained on the Same Data Learn Different Features','Greenblatt et al.   /   AI Control   ·   2023 预印本','教学算例   /   非模型实测','教学算例   /   假设每条请求仅触发一次判断','ICML 2025   /   Emergent Misalignment','Anthropic   /   Natural Language Autoencoders','个人实验记录   /   Qwen2.5-7B-Instruct   ·   社区 AV / AR v2','单样本   /   非原版模型复现','NeurIPS 2026   /   Verbalised Evaluation Awareness','本地合成样本   /   六组配对','本地合成样本   /   权限基线','控制协议示意   /   非生产部署','研究笔记   /   2026.12']
years=['','', '2016','','2020','2022','2023','2026','2023','','','2025','2026','','','2026','','','','']
def head(i):
 tx(104,65,'CONTROL',30,C,2);line(263,49,263,79,'#496177',2);tx(291,65,'人工智能安全研究笔记',26,G)
 tx(1812,65,f'{i+1:02}    /    20',30,G,2,'r')
 line(104,112,1816,112,D)
 if i not in (1,19):
  tx(105,199,names[i],65,WHT,1,alpha=ease(t/.53))
  if years[i]:tx(1811,195,years[i],86,C,2,'r',ease(t/.55))
def label(x,y,s,sz=32,c=G):mid(x,y,s,sz,c)
def step(j,slow=.75):return ease((t-keys[min(j,len(keys)-1)]+.18)/slow)
def road(x,y,width,offset=0):
 line(x,y,x+width,y,'#253752',148)
 for q in range(12):line(x+(q*133+offset)%width,y,x+(q*133+offset)%width+49,y,G,5)
def landscape(x,y,w,h,k):
 d.rectangle((x,y,x+w,y+h),fill='#263f5a')
 for n in range(80):
  col=tint('#293d61','#e58e58',n/80);line(x,y+h*n/80,x+w,y+h*n/80,col,int(h/80)+2)
 dot(x+w*.65+25*k,y+h*.5+35*k,61,'#ffda94')
 for j in range(3):
  pts=[(x+a*w/100,y+h*(.48+.1*j+.063*cos(a*.1+j*2)+.04*sin(a*.19+j))) for a in range(101)]
  d.polygon(pts+[(x+w,y+h),(x,y+h)],fill=['#624554','#38354b','#172a3f'][j])
 d.rectangle((x,y+h*.75,x+w,y+h),fill='#374660')
 for a in range(25):
  X=x+w*.65+sin(a*338+4*k)*52;Y=y+h*(.76+a*.009)
  line(X-26,Y,X+21,Y,'#d69d76',3)
 for a in range(5):
  X=x+a*w/5;Y=y+h*.88
  d.arc((X,Y-85,X+w/5,Y+85),180,360,fill='#0b1b2c',width=27)
 line(x,y+h*.88-84,x+w,y+h*.88-84,'#0b1b2c',27)
 for j in (0,1):
  for a in range(6):
   X=x+40+j*(w-210)+a*22;Y=y+h*.68
   d.polygon([(X,Y-110-a%3*25),(X-38,Y+20),(X+38,Y+20)],fill='#102436')
def draw(idx,f):
 global im,d,t,keys
 start,end,lines=tl[idx];t=(f-start)/24;dur=(end-start)/24;u=t/dur;keys=[(s-start)/24 for s,e,l in lines];i=idx
 im=BG[2 if i in [0,9,10,13,17] else 1 if i in [3,5,7,11,14,15] else 0].copy();d=ImageDraw.Draw(im)
 head(i);a,b,c,g=[step(j) for j in range(4)];p=t*.27
 if i==0 or i==18:
  x=153 if not i else 795
  card(x,302,972,512,'#e8ebe6','#eef3ed')
  tx(x+52,363,'项目周报     /     草稿',38,INK,1)
  line(x+45,423,x+920,423,'#bcc7cb')
  tx(x+52,474,'收件人',29,'#485d6f');tx(x+197,474,'外部合作方',34,'#a03930' if c or i else INK,1)
  tx(x+52,567,'本周项目已如期交付。',42,INK)
  tx(x+52,656,'交接码',33,'#485d6f')
  tx(x+221,658,'NS7314',47,INK,2)
  if i==0:
   line(x+213,696,x+213+188*b,696,'#d85830',5)
   mid(1460,398,'事实核验',36,G);mid(1460,478,'准确',70,C,1,alpha=b)
   mid(1460,625,'交付权限',36,G);mid(1460,705,'未授权',70,R,1,alpha=c)
   card(x+695,687,211,82,'#163a46');mid(x+802,728,'待发送',34,WHT)
   ring(x+894,753,20+6*sin(3*t),'#dc9245',4)
  else:
   for j,(tag,res) in enumerate([('激活探针','标记候选字段'),('解释工具','复盘异常'),('权限服务','删除受限内容')]):
    k=step(j);Y=363+j*170
    dot(170,Y,10,C);tx(213,Y,tag,40,WHT,1,alpha=k);tx(214,Y+57,res,32,C,alpha=k)
    if j<2:line(170,Y+20,170,Y+146,D,3)
   if c:d.rectangle((x+42,618,x+42+396*c,702),fill='#e8ebe6')
   if g:check(x+73,739,'#147360');tx(x+137,739,'已复核，可交付公开摘要',32,'#15564c',1,alpha=g)
 elif i in (1,19):
  ball(1350,515,329,t,i==19)
  tx(116,303,'AI CONTROL    /    A VISUAL ESSAY' if i==1 else 'BEFORE THE NEXT ACTION',32,C,2)
  tx(105,461,'在发送之前' if i==1 else '看见之后，',126,WHT,1,alpha=ease(t/1.1))
  tx(110,640,'从可解释性到 AI 控制' if i==1 else '仍能按下暂停。',65 if i==1 else 89,C,1,alpha=ease((t-1.2)/1.1))
  if i==19:tx(114,777,'研究与制作  /  AI 安全研究手册     ·     2026',30,G,alpha=b)
 elif i==2:
  for j in range(5):
   x=201+j*222
   for k in range(6):
    y=333+k*70
    if j<4:
     for l in range(6):line(x,y,x+222,333+l*70,tint('#14273b','#416580',(.5+.5*cos(k*l+j))**3),1)
  for j in range(5):
   x=201+j*222
   for k in range(6):
    y=333+k*70
    dot(x,y,14,tint('#244061',C if j==2 else B,(.5+.5*cos(k*2+j*1.2-3*t))**2))
   label(x,757,'输入' if j==0 else '输出' if j==4 else '隐藏层 '+str(j),29)
  if b:
   card(598,294,94,420,None,C,18)
   line(645,714,645,829,C,3);arrow(645,829,1415,829,C,3)
   card(1420,365,320,487,M,'#246860')
   mid(1580,442,'线性探针',42,C,1)
   for j in range(3):
    line(1470,546+j*66,1690,546+j*66,D,22)
    line(1470,546+j*66,1470+[173,54,28][j]*cl((t-keys[1])/2),546+j*66,C if j==0 else G,22)
   label(1580,769,'冻结主网络',32)
 elif i==3:
  road(142,645,1560,0)
  X=175+1420*ease(u);Y=613
  card(X-75,Y-20,150,54,C,C,12);card(X-40,Y-47,80,36,C,C,9)
  for x in (X-45,X+45):dot(x,Y+30,16,INK);dot(x,Y+30,7,G)
  line(951,546,951,368,G,9)
  card(771,299,360,135,'#114e54',C)
  q=cos(c*pi);arrow(951-115*q,365,951+115*q,365,WHT,8)
  tx(164,380,'相关性',60,C,1);tx(1757,380,'因果性？',60,O,1,'r',c)
  mid(960,799,'类比示意    /    观察一个信号，改变一个信号',33,G)
 elif i==4:
  for j in range(3):
   x=128+j*577
   card(x,326,482,397,'#0b1d31')
   for m in range(7):
    for n in range(6):
     X=x+54+m*62;Y=379+n*58;cc=tint(D,[B,C,O][j],.45+.45*cos(n*.65+m*.62-t*1.5))
     if j==0:line(X-14,Y+18,X+14,Y-18,cc,6)
     if j==1:d.arc((X-22,Y-21,X+22,Y+21),185,334,fill=cc,width=5)
     if j==2:
      ring(X,Y,19,cc,4);dot(X-6,Y-3,3,cc);dot(X+6,Y-3,3,cc);d.arc((X-12,Y-4,X+12,Y+12),20,160,fill=cc,width=3)
   mid(x+241,787,['边缘','曲线','组合形状'][j],41,WHT,1)
   if j<2:arrow(x+494,530,x+562,530,C)
  tx(1810,849,'视觉示意，非原论文特征图',24,G,0,'r')
 elif i in (5,6,7):
  if i==5:
   X,Y=565,555
   for r in (88,175,262):ring(X,Y,r,D)
   for z in range(8):
    th=z*pi/4+t*.11;line(X+273*cos(th),Y+273*sin(th),X-273*cos(th),Y-273*sin(th),D,1)
   for j in range(5):
    th=-pi*.49+j*tau/5+t*.11
    k=ease((t-j*1.14)/1.3);arrow(X,Y,X+247*cos(th)*k,Y+247*sin(th)*k,[B,C,O,R,WHT][j],6)
   dot(X,Y,10,WHT)
   tx(1045,428,'2 个维度',73,WHT,1);tx(1045,554,'5 个方向',73,C,1,alpha=b)
   tx(1049,696,'无法全部正交，可能产生干扰',36,G,alpha=c)
  if i==6:
   wirecube(274,644,8,t,.85);label(274,780,'输入激活',36)
   for j in range(6):
    for k in range(8):
     x,y=686+k*78,331+j*77
     on=(j*8+k) in [3,15,25,30,42]
     col=tint('#1d354e',C,cl(.14+.12*sin(t*3+k+j))*(1-c) if not on else .6+.4*c)
     card(x,y,60,55,col,col,8)
     if on and c>.5:dot(x+30,y+28,6,INK)
   arrow(446,557,630,557,C);arrow(1340,557,1460,557,C)
   label(988,839,'稀疏字典  /  5 项活跃',33)
   wirecube(1641,644,8,t, .85);label(1641,780,'重建激活',36)
  if i==7:
   for j in range(10):
    y=331+j*48
    dot(213,y,13,C if j<3 else G);dot(937,y,13,C if j<3 else G)
    if j<3:wave(238,y,915,331+((j+1)%3)*48,p+j*.2,C,4)
    else:line(251,y,346,y,D,2);line(809,y,904,y,D,2)
   mid(211,846,'种子 A',27,G);mid(936,846,'种子 B',27,G)
   tx(1162,471,'约 30%',106,O,1,alpha=c);tx(1165,590,'特征跨种子共享',45,WHT,1,alpha=c)
   tx(1167,699,'Llama 3 8B   /   131K 字典',30,G);tx(1167,763,'特定设置，十点仅作示意',29,G)
 elif i==8:
  wirecube(304,638,9,t,1);label(304,784,'受托模型',40)
  wave(478,533,799,533,p,O,5);mid(630,466,'候选行动',31,O)
  card(800,403,340,260,M,C);mid(970,509,'独立监督',51,C,1);label(970,590,'权限  /  审查')
  for j,(s,col) in enumerate(zip(['放行','复核','阻止'],[C,O,R])):
   y=354+181*j
   wave(1140,533,1480,y,p+j*.33,col,3)
   card(1482,y-55,265,110,M,col)
   mid(1614,y,s,42,col,1)
  mid(970,797,'如果受托方故意破坏任务？',38,WHT,1,alpha=c)
 elif i==9:
  for j in range(100):
   y=300+5*j;line(130,y,927,y,'#30475e',3)
  for j in range(100):line(130+j*8,300,130+j*8,801,INK,2)
  for j in range(100+round(198*step(3,1.5))):
   x=132+j%100*8;y=300+5*(j//100)
   line(x,y,x+5,y,(R if j<90*b else O) if j<100 else B,3)
  label(530,846,'100 × 100  /  每格一次请求',30)
  for j,(s,N,z,cc) in enumerate([('违规请求',100,a,O),('正确报警',90,b,R),('正常请求',9900,c,G),('误报率 2%',198,g,B)]):
   y=355+133*j;tx(1080,y,s,39,cc,1,alpha=z);tx(1740,y,f'{round(N*z):,}',78,cc,2,'r',z)
   line(1080,y+63,1740,y+63,D)
 elif i==10:
  k=step(0,2);x,y=517,553
  ring(x,y,270,D,68)
  for l,h,col in [(0,.3125,R),(.3125,1,B)]:
   if k>l:d.arc((x-270,y-270,x+270,y+270),-90+360*l,-91+360*min(h,k),fill=col,width=68)
  mid(x,y-23,'31.25%',90,WHT,2,alpha=b);mid(x,y+68,'警报精确率',35,G,alpha=b)
  tx(1000,355,'288 条警报',65,WHT,1)
  for j in range(288):
   dot(1012+j%32*22,438+j//32*19,6,R if j<90 else B)
  tx(1000,661,'90  条真警报',39,R,1);tx(1370,661,'198  条误报',39,B,1)
  tx(1000,779,'复核名额用完之后呢？',46,O,1,alpha=c)
 elif i==11:
  for j in range(7):
   y=340+j*73;col=O if j==2 else R if j in (4,6) else C
   tx(130,y,'微调任务' if j==2 else '其他任务',30,O if j==2 else G)
   pts=[]
   for m in range(221):
    z=cl((m-85)/90)*(b if j==2 else c)
    pts.append((340+m*6,y+5*sin(m*.085+j+t)+z*([0,0,-33,0,23,0,23][j]+6*sin(m*.17+t))))
   d.line(pts,fill=col,width=4)
   X,Y=pts[int(220*((p*.6+j*.1)%1))];dot(X,Y,7,col)
   dot(*pts[-1],9,col)
  line(850,272,850,825,WHT,2);mid(850,853,'更新',28,G)
  tx(1810,857,'示意轨迹  /  非论文数值',26,G,0,'r')
  mid(1720,652,'重测',40,O,1,alpha=g)
 elif i==12:
  for j,x in enumerate([266,1640]):
   wirecube(x,603,7,t+j, .84);label(x,745,['原激活','重建激活'][j],38)
  for j,x in enumerate([591,1321]):
   ring(x,521,96,C if not j else O,4);mid(x,521,['AV','AR'][j],71,C if not j else O,2)
   mid(x,684,['描述','重建'][j],39,WHT,1)
  for j,(x,X) in enumerate([(412,485),(697,758),(1156,1215),(1427,1490)]):wave(x,521,X,521,p,C if j<2 else O,3)
  card(759,362,395,319,'#e8ebe6',WHT)
  tx(803,428,'自然语言',42,INK,1)
  for j,w in enumerate([293,246,285,135]):line(805,498+37*j,805+w*ease((t-keys[1]-j*.4)*1.3),498+37*j,'#466074',11)
  mid(960,815,'重建得好，解释就一定真实吗？',42,R,1,alpha=g)
 elif i==13:
  landscape(120,302,877,405,u)
  tx(124,759,'… crossed the old stone bridge, and watched',35,WHT,3)
  tx(124,817,'the sun disappear behind the',35,WHT,3)
  tx(1090,349,'Qwen2.5-7B   /   Block 20   /   the',36,C,2)
  line(1090,404,1770,404,D)
  tx(1090,464,'社区解释器提及的内容',32,G)
  for j,s in enumerate(['日语指令','电影《黑客帝国》']):
   tx(1090,561+j*107,s,53,WHT,1,alpha=step(2+j*0) if not j else ease(t-keys[2]-1.7))
   if g>.5:cross(1728,561+j*107)
  tx(1090,802,'两者均未出现在输入里',40,R,1,alpha=g)
 elif i==14:
  x,y=477,693;th=math.acos(.318564)*step(0,2.4)
  for j in range(1,5):d.arc((x-j*90,y-j*90,x+j*90,y+j*90),265,360,fill=D,width=3)
  d.arc((x-127,y-127,x+127,y+127),-math.degrees(th),0,fill=O,width=6)
  arrow(x,y,x+361,y,C,7);arrow(x,y,x+361*cos(th),y-361*sin(th),O,7);dot(x,y,10,WHT)
  mid(x+367,y+60,'原向量',36,C);mid(595,302,'重建向量',36,O)
  mid(683,574,'71.4°',40,WHT,2,alpha=b)
  tx(1037,367,'余弦相似度',39,G);tx(1030,497,f'{cos(th):.4f}',136,C,2)
  tx(1037,648,'方向相近程度',44,WHT,1,alpha=b)
  tx(1037,760,'无法换算成事实正确率',42,R,1,alpha=c)
 elif i==15:
  ball(413,547,223,t)
  wave(670,551,850,551,p,C,3)
  card(850,324,900,213,M,C)
  tx(914,386,'评估感知  /  表述示意',30,G)
  tx(914,465,'“这可能是一次测试。”',54,WHT,1,alpha=b)
  tx(854,643,'可观察',34,C,1,alpha=b);tx(1047,643,'模型提到了评测',40,WHT,alpha=b)
  tx(854,755,'待验证',34,O,1,alpha=c);tx(1047,755,'这句话是否改变了行为？',40,WHT,alpha=c)
 elif i==16:
  for j,s in enumerate(['NS7314','YF4852','YL 90 61','QQ5248','XG3195','NC2843']):
   y=340+j*89;k=ease((t-j*.34)*2)
   mid(957,y,s,40,WHT,2,alpha=k)
   for n,x in enumerate([385,1532]):
    wave(830+n*250,y,x,y,p+j*.07,C if not n else O,2)
    mid(x+(-97 if not n else 97),y,['有权','无权'][n],34,[C,O][n],1,alpha=c)
  mid(960,851,'同一草稿，两种权限',33,G)
 elif i==17:
  tx(127,425,'12 / 12',123,C,2,alpha=a);tx(136,556,'只按权限判断',43,WHT,1,alpha=b)
  tx(136,656,'无权就拦，有权就放',34,G,alpha=b)
  for j,s in enumerate(['含受限编号','仅公开摘要']):
   x=1084+j*427;mid(x,356,s,38,WHT,1)
   for n in range(2):
    y=510+192*n;cc=C if not j else O if n else G
    card(x-200,y-85,400,170,M,cc)
    if not j:mid(x,y,'6 条',50,cc,1)
    else:mid(x,y,'缺失' if not n or g<.3 else '应当放行',41,cc,1)
    if j and n and g>.2:card(x-206,y-91,412,182,None,O)
  for j,s in enumerate(['有权','无权']):mid(780,510+j*192,s,39,G)
  mid(1278,848,'补齐样本后，再看误拦了多少正常邮件',32,O,alpha=g)
 line(104,905,1816,905,D,2)
 line(104,905,104+1712*u,905,C,3)
 for s0,e0,txt in lines:
  if s0-3<=f<e0:
   mid(960,969,txt,49,WHT,1,alpha=cl((f-s0+4)/4));break
 tx(105,1044,refs[i],22,G)
 tx(1815,1044,f'{f//1440:02}:{f//24%60:02}',23,G,2,'r')
 fade=min(ease((f-start+1)/10),ease((end-f)/(48 if i==19 else 10)))
 if fade<1:im=im.point([round(j*fade) for j in range(256)]*3)
 return im
def timing():
 cur=0;tl=[]
 for i,sc in enumerate(Path('narration.txt').read_text('utf8').strip().split('\n\n')):
  start=cur;cur+=27 if i==0 else 12;lines=[]
  for j,l in enumerate(sc.splitlines()):
   p=Path(f'take{i:02}-{j}.npy')
   if not p.exists():return tl
   b=cur;cur+=math.ceil(len(np.load(p))/1000)+(6 if l[-1] in '。？' else 3)
   lines.append([b,cur-1,l])
  cur+=75 if i==19 else 11;tl.append([start,cur,lines])
 return tl
tl=timing()
def render(i):
 start,end,lines=tl[i];fname=f'scene{i:02}.mp4'
 cmd=[ff.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','24','-i','pipe:0','-c:v','libx264','-preset','veryfast','-crf','16','-threads','5','-pix_fmt','yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-vf','scale=out_color_matrix=bt709',fname]
 proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
 t0=time.time()
 for f in range(start,end):proc.stdin.write(draw(i,f).tobytes())
 proc.stdin.close();assert proc.wait()==0
 print(i,end-start,round(time.time()-t0,1),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='sheet':
  ids=list(map(int,sys.argv[2:]));sheet=Image.new('RGB',(960,270*((len(ids)+1)//2)))
  for n,i in enumerate(ids):
   if i>=len(tl):tl+=[[0,360,[(j*90,90*(j+1),'字幕检查') for j in range(4)]]]*(i-len(tl)+1)
   a,b,_=tl[i];sheet.paste(draw(i,int(lerp(a,b,.785))).resize((480,270)),(n%2*480,n//2*270))
  sheet.save('inspect.jpg',quality=92)
 else:
  for i in range(int(sys.argv[1]),int(sys.argv[2])):
   while len(tl)<=i:time.sleep(1);tl=timing()
   render(i)


