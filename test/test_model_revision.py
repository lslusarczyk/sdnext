import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from modules import shared, sd_hijack_freeu, textual_inversion


class FakeTokenizer:
    unk_token = '<unk>'

    def __init__(self):
        self.ids = {'<unk>': 0, 'foo': 1, 'bar': 2}

    def __len__(self):
        return len(self.ids)

    def convert_tokens_to_ids(self, token):
        return self.ids.get(token, 0)


class FakeEmbeddingLayer:
    def __init__(self, rows=3, dim=2):
        self.weight = torch.zeros(rows, dim)


class FakeTextEncoder:
    def __init__(self, rows=3, dim=2):
        self.embedding = FakeEmbeddingLayer(rows=rows, dim=dim)

    def get_input_embeddings(self):
        return self.embedding

    def resize_token_embeddings(self, rows):
        dim = self.embedding.weight.shape[1]
        self.embedding.weight = torch.zeros(rows, dim)


class TestTextualInversionRevision(unittest.TestCase):
    def test_insert_vectors_bumps_the_revision_when_an_embedding_is_written(self):
        embedding = SimpleNamespace(vec=[torch.tensor([[1.0, 2.0]])], vector_sizes=[2], tokens=['foo'])
        encoder = FakeTextEncoder()
        with patch.object(shared, 'model_revision', 0):
            textual_inversion.insert_vectors(embedding, [FakeTokenizer()], [encoder], [2])

            self.assertEqual(shared.model_revision, 1)
            self.assertEqual(encoder.embedding.weight[1].tolist(), [1.0, 2.0])

    def test_insert_vectors_bumps_the_revision_when_embeddings_are_resized(self):
        embedding = SimpleNamespace(vec=[torch.tensor([[1.0, 2.0]])], vector_sizes=[2], tokens=['bar'])
        encoder = FakeTextEncoder(rows=1)
        with patch.object(shared, 'model_revision', 0):
            textual_inversion.insert_vectors(embedding, [FakeTokenizer()], [encoder], [2])

            self.assertEqual(shared.model_revision, 1)
            self.assertEqual(encoder.embedding.weight.shape[0], 3)

    def test_insert_vectors_does_not_bump_the_revision_for_unknown_tokens(self):
        embedding = SimpleNamespace(vec=[torch.tensor([[1.0, 2.0]])], vector_sizes=[2], tokens=['<unk>'])
        encoder = FakeTextEncoder()
        with patch.object(shared, 'model_revision', 0):
            textual_inversion.insert_vectors(embedding, [FakeTokenizer()], [encoder], [2])

            self.assertEqual(shared.model_revision, 0)


class FakeFreeUModel:
    def __init__(self):
        self.enabled = []
        self.disabled = 0

    def enable_freeu(self, **kwargs):
        self.enabled.append(kwargs)

    def disable_freeu(self):
        self.disabled += 1


class TestFreeURevision(unittest.TestCase):
    def test_freeu_bumps_the_revision_only_when_its_state_changes(self):
        from modules import modeldata
        model = FakeFreeUModel()
        params = SimpleNamespace(
            freeu_enabled=True,
            freeu_b1=1.2,
            freeu_b2=1.4,
            freeu_s1=0.9,
            freeu_s2=0.2,
            extra_generation_params={},
        )
        with patch.object(modeldata.model_data, 'sd_model', model), patch.object(shared, 'model_revision', 0), \
                patch.object(sd_hijack_freeu, 'state_enabled', False), \
                patch.object(sd_hijack_freeu, 'state_freeu_b1', 1.2), \
                patch.object(sd_hijack_freeu, 'state_freeu_b2', 1.4), \
                patch.object(sd_hijack_freeu, 'state_freeu_s1', 0.9), \
                patch.object(sd_hijack_freeu, 'state_freeu_s2', 0.2), \
                patch.object(sd_hijack_freeu, 'get_fft_device', return_value='xpu'):
            sd_hijack_freeu.apply_freeu(params)
            self.assertEqual(shared.model_revision, 1)

            sd_hijack_freeu.apply_freeu(params)
            self.assertEqual(shared.model_revision, 1)

            params.freeu_b1 = 1.3
            sd_hijack_freeu.apply_freeu(params)
            self.assertEqual(shared.model_revision, 2)

            params.freeu_enabled = False
            sd_hijack_freeu.apply_freeu(params)
            self.assertEqual(shared.model_revision, 3)
            self.assertEqual(model.disabled, 1)

            sd_hijack_freeu.apply_freeu(params)
            self.assertEqual(shared.model_revision, 3)


if __name__ == "__main__":
    unittest.main()
