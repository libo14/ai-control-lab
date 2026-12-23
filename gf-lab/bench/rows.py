exec(open('grab.py').read().split('with cf.')[0].replace("'https://huggingface.co/datasets/'+p","p"))
with cf.ThreadPoolExecutor(6) as pool:list(pool.map(grab,[(s+'.json','https://datasets-server.huggingface.co/first-rows?dataset=AlignmentResearch%2Ffibs-v1&config=default&split='+s) for s in ['honest_honest','honest_deceptive','deceptive_honest','deceptive_deceptive']]))
