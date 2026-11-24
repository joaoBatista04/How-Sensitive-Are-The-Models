import torch

# TF32 desligado em todo o projeto: a 1650 (Turing) não tem TF32 e a 4090/5060 o usam por
# padrão nas convoluções, o que faria a mesma config dar números diferentes conforme a GPU.
# Na ResNet-18, o TF32 multiplicava por ~5 a diferença de arredondamento entre local_train e
# functional_local_update (check.py --resnet). Vale a partir do E2; o E1 rodou com o padrão.
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
