from unittest.mock import MagicMock

import pandas as pd
import pytest

from llm_val.val_test.data_quality.valtest_annotation_quality_agent import valtest_annotation_quality_agent


def _make_binary_data():
    '''
    Создание тестового датасета: 3 асессора, 4 сессии, бинарная метрика
    '''
    return pd.DataFrame({
        'assessor_id': [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3],
        'session_id': [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
        'quality_metric': [1, 1, 0, 1, 0, 1, 0, 0, 0, 1, 1, 1]
    })


def _make_binary_sample():
    return {
        'X': _make_binary_data(),
        'y': pd.DataFrame({'session_id': [1, 2, 3, 4], 'quality_metric': [1, 1, 0, 1]}),
    }


class TestValtestAnnotation:

    def test_output_format_default(self):
        sampler = MagicMock()
        sampler.test = _make_binary_sample()
        result = valtest_annotation_quality_agent(sampler, exec_env='default')
        assert isinstance(result, dict)
        assert set(result.keys()) == {'report', 'precomputed'}
        assert isinstance(result['report'], dict)
        assert isinstance(result['precomputed'], dict)

    def test_output_format_sberds(self):
        sampler = {'test': {name: table.to_dict() for name, table in _make_binary_sample().items()}}
        result = valtest_annotation_quality_agent(sampler, exec_env='sberds')
        assert isinstance(result, dict)
        assert set(result.keys()) == {'report', 'precomputed'}
        assert isinstance(result['report'], dict)
        assert isinstance(result['precomputed'], dict)

    def test_precomputed_used_without_sampler(self):
        sampler = {'test': _make_binary_sample()}
        original = valtest_annotation_quality_agent(sampler, is_info=False)
        restored = valtest_annotation_quality_agent(None, is_info=False, **original['precomputed'])
        assert restored['precomputed'] == original['precomputed']
        assert restored['report']['semaphore'] == original['report']['semaphore']
        pd.testing.assert_frame_equal(
            restored['report']['result_dataframes'][0], original['report']['result_dataframes'][0],
        )

    def test_precomputed_keys(self):
        sampler = MagicMock()
        sampler.test = _make_binary_sample()
        result = valtest_annotation_quality_agent(sampler)
        assert set(result['precomputed']) == {'criteria_stats'}

    @pytest.mark.parametrize(('second_value', 'expected_color'), [(0.05, 'red'), (None, 'green')])
    def test_worst_applicable_semaphore_across_criteria(self, second_value, expected_color):
        first = {
            'criterion': 'a_metric', 'check': 'Каппа Флейса', 'value': 0.9,
            'primary': True, 'label': None, 'target_rate': None, 'comment': '',
        }
        second = dict(first, criterion='b_metric', value=second_value)
        result = valtest_annotation_quality_agent(None, criteria_stats=[first, second], is_info=False)
        assert result['report']['semaphore'] == expected_color
