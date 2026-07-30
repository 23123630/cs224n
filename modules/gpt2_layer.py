from torch import nn

import torch.nn.functional as F

from modules.attention import CausalSelfAttention

class GPT2Layer(nn.Module):
  def __init__(self, config):
    super().__init__()
    # Multi-head attention.
    self.self_attention = CausalSelfAttention(config)
    # Add-norm for multi-head attention.
    self.attention_dense = nn.Linear(config.hidden_size, config.hidden_size)
    self.attention_layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
    self.attention_dropout = nn.Dropout(config.hidden_dropout_prob)
    # Feed forward.
    self.interm_dense = nn.Linear(config.hidden_size, config.intermediate_size)
    self.interm_af = F.gelu
    # Add-norm for feed forward.
    self.out_dense = nn.Linear(config.intermediate_size, config.hidden_size)
    self.out_layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
    self.out_dropout = nn.Dropout(config.hidden_dropout_prob)

  def add(self, input, output, dense_layer, dropout):
    """
    TODO: Implement this helper method for the forward function.
      - This function is applied after the multi-head attention layer as well as after the feed forward layer.
      - GPT-2 layer applies dropout to the transformed output of each sub-layer,
        before it is added to the sub-layer input. WE DO NOT APPLY THE LAYER NORM
        IN THIS FUNCTION.
    """
    ### YOUR CODE HERE
     # 对 Attention 或 FFN 的结果做线性变换。
    output = dense_layer(output)

    # 训练时随机丢弃部分特征。
    output = dropout(output)

    # 残差连接：子层输入 + 子层输出。
    return input + output
    


  def forward(self, hidden_states, attention_mask):
    """
    TODO: Implement the forward pass. Some key points to consider:
           - A multi-head attention layer (CausalSelfAttention) that computes self-attention based on masked inputs.
           - Layer normalization applied *before* the attention layer and feed-forward layer.
           - Apply dropout, residual connection, and layer normalization according to the plot in the assignment. (Use self.add)
           - A feed-forward layer that applies transformations to further refine the hidden states.
    """
    # ============================================================
    # 1. Self-Attention 子层
    # ============================================================

    # GPT-2 使用 Pre-LayerNorm：
    # 先归一化，再送入 Attention。
    attention_input = self.attention_layer_norm(hidden_states)

    # Causal Self-Attention 输出：
    # [batch_size, seq_len, hidden_size]
    attention_output = self.self_attention(
      attention_input,
      attention_mask
    )

    # Linear -> Dropout -> Residual
    hidden_states = self.add(
      input=hidden_states,
      output=attention_output,
      dense_layer=self.attention_dense,
      dropout=self.attention_dropout
    )

    # ============================================================
    # 2. Feed-Forward 子层
    # ============================================================

    # 同样先做 LayerNorm。
    feed_forward_input = self.out_layer_norm(hidden_states)

    # hidden_size -> intermediate_size
    feed_forward_output = self.interm_dense(feed_forward_input)

    # GELU 激活函数。
    feed_forward_output = self.interm_af(feed_forward_output)

    # intermediate_size -> hidden_size
    # 然后 Dropout 和残差连接。
    hidden_states = self.add(
      input=hidden_states,
      output=feed_forward_output,
      dense_layer=self.out_dense,
      dropout=self.out_dropout
    )

    return hidden_states
    

