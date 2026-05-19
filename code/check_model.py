import torch
import os

model_path = os.path.expanduser("~/.cache/huggingface/hub/models--speechbrain--emotion-recognition-wav2vec2-IEMOCAP/snapshots/117a9c3dff08be81a3628eecf6a66b547ec1659b/model.ckpt")
state_dict = torch.load(model_path, map_location='cpu')
print('Keys:', state_dict.keys())
for k, v in state_dict.items():
    if hasattr(v, 'shape'):
        print(f'{k}: {v.shape}')
    else:
        print(f'{k}: {type(v)}')