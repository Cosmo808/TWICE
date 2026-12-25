import torch
from vllm.v1.worker.gpu_worker import Worker

from ..checkpoints import load_checkpoint
from .features import LiveFeatures


class PredictorWorker(Worker):
    def load_model(self):
        super().load_model()
        checkpoint = self.vllm_config.additional_config["twice_checkpoint"]
        predictor, _, _ = load_checkpoint(checkpoint, self.device)
        if predictor.head.fc[0].in_features != self.model_config.get_hidden_size():
            raise ValueError("Predictor and target model have different hidden sizes")
        self.features = LiveFeatures(predictor)

    def execute_model(self, scheduler_output):
        self.features.release(scheduler_output.finished_req_ids)
        return super().execute_model(scheduler_output)

    @torch.inference_mode()
    def sample_tokens(self, grammar_output):
        events = self.features.observe(self.model_runner)
        output = super().sample_tokens(grammar_output)
        if callable(events):
            events = events()
        if output is not None:
            output.length_predictions = events
        elif events:
            raise RuntimeError("Live predictor events have no corresponding sampler output")
        return output
