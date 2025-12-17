# 训练中文 Mini-GPT 的配置文件 (RTX 3060 12GB 适配版 - 字符级)

out_dir = 'out-chinese-char'
eval_interval = 50 
eval_iters = 20
log_interval = 10 

always_save_checkpoint = True

dataset = 'chinese'
init_from = 'scratch' 

# 字符级训练，数据集极小，block_size 必须小于验证集长度 (245)
block_size = 64 
batch_size = 12 

# 模型架构
n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.2

learning_rate = 1e-3 
max_iters = 500 # 数据太少，500步足够了
lr_decay_iters = 500 
min_lr = 1e-4 
beta2 = 0.99 

warmup_iters = 50 

device = 'cuda'
compile = False 