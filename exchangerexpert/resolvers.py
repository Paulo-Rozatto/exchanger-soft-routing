from omegaconf import OmegaConf

OmegaConf.register_new_resolver("named_run", lambda name: f"{name}/" if name else "")