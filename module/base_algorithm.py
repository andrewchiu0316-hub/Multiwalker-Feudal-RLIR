import torch

class BaseAlgorithm:
    def __init__(self):
        # 設定運算裝置 (GPU 或 CPU)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    def train(self):
        raise NotImplementedError
        
    def sample_action(self, *args, **kwargs):
        raise NotImplementedError
        
    def episode_reset(self):
        pass
        
    def save_model(self, ckpt: dict):
        raise NotImplementedError
        
    def load_model(self, ckpt: dict):
        raise NotImplementedError