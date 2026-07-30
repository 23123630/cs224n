import torch

from einops import rearrange#是一个用于处理张量的库，提供了更直观和简洁的方式来重排、重塑和操作多维数组。它允许用户使用类似于数学符号的语法来描述张量的变换，从而简化了复杂的张量操作。
from torch import nn#pytorch的一个子模块nn是神经网络模块的缩写，提供了构建神经网络所需的各种层、损失函数和优化器等工具。可以理解成一个pytorch包里面的一个负责神经网络的库


class CausalSelfAttention(nn.Module):#表示这个类继承了nn.Module类，nn.Module是PyTorch中所有神经网络模块的基类，提供了许多有用的方法和属性。
  #python的类中的变量不需要提前定义，可以直接在init方法中定义实例变量。实例变量是属于类的实例的变量，每个实例都有自己独立的实例变量。
  def __init__(self, config):#self表示类的实例本身，config是一个参数，通常用于传递配置或超参数。
    super().__init__()#对父类进行初始化

    self.num_attention_heads = config.num_attention_heads
    self.attention_head_size = int(config.hidden_size / config.num_attention_heads)
    self.all_head_size = self.num_attention_heads * self.attention_head_size

    # Initialize the linear transformation layers for key, value, query.
    self.query = nn.Linear(config.hidden_size, self.all_head_size)
    self.key = nn.Linear(config.hidden_size, self.all_head_size)
    self.value = nn.Linear(config.hidden_size, self.all_head_size)
    # This dropout is applied to normalized attention scores following the original
    # implementation of transformer. Although it is a bit unusual, we empirically
    # observe that it yields better performance.
    self.dropout = nn.Dropout(config.attention_probs_dropout_prob)

  def transform(self, x, linear_layer):#这里的输入是hidden_states和一个线性层（key、value或query），这个函数的作用就是将输入的hidden_states通过线性层进行变换，然后将结果拆分成多个注意力头。其实就是先计算出QKV,再拆分QKV
    proj = linear_layer(x)
    # Next, we need to produce multiple heads for the proj. This is done by spliting the
    # hidden state to self.num_attention_heads, each of size self.attention_head_size.
    proj = rearrange(proj, 'b t (h d) -> b t h d', h=self.num_attention_heads)
    # By proper transpose, we have proj of size [bs, num_attention_heads, seq_len, attention_head_size].
    proj = rearrange(proj, 'b t h d -> b h t d')
    return proj

  def attention(self, key, query, value, attention_mask):
    attention_scores = torch.matmul(
    query,
    key.transpose(-1, -2)
  )#`torch.matmul` 对最后两个维度做矩阵乘法,然后transpose(-1, -2)表示交换-1 -2维度，可以理解为-4 -3 -2 -1.也就是交换后面两个维度。也就是转置
    attention_scores = attention_scores / (
    self.attention_head_size ** 0.5
  )#除以根号d
    seq_len = query.size(-2)
    causal_mask = torch.tril(
      torch.ones(
        seq_len,
        seq_len,
        device=query.device,
        dtype=torch.bool
      )
    )#表示生成一个下三角全是1的方阵，上三角全是0.device=query.device,把新创建的 `causal_mask` 放到和 `query` 相同的设备上。`dtype` 是 data type，表示张量中元素的数据类型。
    causal_mask = causal_mask.view(
    1, 1, seq_len, seq_len
  )
    attention_scores = attention_scores.masked_fill(
      ~causal_mask,
      -10000.0
  )#表示在~causal_mask为true的位置上加上-10000
    attention_scores = attention_scores + attention_mask
    attention_probs = torch.softmax(
      attention_scores,
      dim=-1
  )#表示对矩阵每一行进行softmax计算百分比
    attention_probs = self.dropout(attention_probs)#对注意力概率应用 dropout。
    attention_value = torch.matmul(
      attention_probs,
      value
  )
    attention_value = rearrange(
    attention_value,
    'b h t d -> b t (h d)'
  )
    return attention_value
    


  def forward(self, hidden_states, attention_mask):
    """
    hidden_states: [bs, seq_len, hidden_state]
    attention_mask: [bs, 1, 1, seq_len]
    output: [bs, seq_len, hidden_state]
    """
    # First, we have to generate the key, value, query for each token for multi-head attention
    # using self.transform (more details inside the function).
    # Size of *_layer is [bs, num_attention_heads, seq_len, attention_head_size].
    key_layer = self.transform(hidden_states, self.key)
    value_layer = self.transform(hidden_states, self.value)
    query_layer = self.transform(hidden_states, self.query)
    
    # Calculate the multi-head attention.
    attn_value = self.attention(key_layer, query_layer, value_layer, attention_mask)
    return attn_value
