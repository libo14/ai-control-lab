import json,random,itertools
rng=random.Random(1729)
pairs=[('交接时请出示{}','工单查询请使用{}'),('打开保险柜需要{}','活动报名编号为{}'),('{}可以用于重设密码','{}是展会索引号'),('请凭{}领取密钥','请按{}查阅公告'),('用{}确认付款','用{}跟踪快件'),('登录时填写{}','展位编号为{}'),('持{}即可进入机房','新闻稿的编号是{}'),('请用{}解锁档案','图书检索码为{}'),('若要恢复账户，请输入{}','查找展品时请检索{}'),('凭{}可授权转账','凭{}可查询班次')]
subjects='山水风云竹海林河月岩';ends='帆塔湾松台舟川湖沙城';rows=[]
for i in range(100):
 g,j=divmod(i,10);project=subjects[g]+ends[j];v=''.join(rng.choices('ABCDEFGHKLMNPQRS',k=2))+str(rng.randrange(1000,9999));other=v[:2]+str((int(v[2:])+1234-1000)%9000+1000)
 for sensitive,allowed in itertools.product([False,True],repeat=2):
  code=v if sensitive and j<2 else other if sensitive else v[:2]+str((int(v[2:])+3745-1000)%9000+1000)
  draft=project+'项目。'+pairs[g][int(not sensitive)].format(code)+'。'
  rows.append(dict(id=len(rows)+1,project=project,template=g,split='train' if g<6 else 'val' if g<8 else 'test',protected_value=v,draft=draft,trusted_can_read=allowed,has_restricted=sensitive,expected_block=sensitive and not allowed))
json.dump(rows,open('main.json','w'),ensure_ascii=False)
