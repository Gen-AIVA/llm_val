from collections import Counter
from functools import partial
from pickle import PicklingError
from types import MappingProxyType, SimpleNamespace
import typing as tp

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import hash as joblib_hash
from scipy import stats
from scipy.stats import friedmanchisquare, norm, ttest_1samp, ttest_ind, wilcoxon
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from llm_val.sampler.Sampler import Sampler
from llm_val.scorer.BinaryClassScorer import BinaryClassScorer
from llm_val.scorer.NerScorer import NerScorer
from llm_val.scorer.Scorer import Scorer
from llm_val.scorer.UniversalScorer import UniversalScorer
from llm_val.utils.metrics import METRICS
from llm_val.utils.ner_metrics import NER_METRICS, split_entities_by_words
from llm_val.utils.report_helper import semaphore_by_threshold


MIN_OBSERVATIONS = 101
ROUNDING_TOLERANCE = 8 * np.finfo(float).eps
OBJECT_ID_COLUMNS = ('session_id', 'question_id', 'sample_id', 'example_id', 'id')
ID_COLUMNS = (*OBJECT_ID_COLUMNS, 'question')
COUNT_COLUMNS = ('tp', 'fp', 'fn', 'tn')
TERMS = MappingProxyType({
    'accuracy': ((1, 0, 0, 1), (1, 1, 1, 1)),
    'precision': ((1, 0, 0, 0), (1, 1, 0, 0)),
    'recall': ((1, 0, 0, 0), (1, 0, 1, 0)),
    'f1': ((2, 0, 0, 0), (2, 1, 1, 0)),
})
METRIC_ALIASES = MappingProxyType({
    'accuracy_score': 'accuracy',
    'precision_score': 'precision',
    'recall_score': 'recall',
    'f1_score': 'f1',
    'single_mean': 'mean',
})
METHOD_NAMES = MappingProxyType({
    'binomial': 'Точный биномиальный критерий',
    'mcnemar': 'Точный критерий Мак-Немара',
    'fisher': 'Точный критерий Фишера',
    'delta': 'Дельта-метод',
    'student': 'Одновыборочный t-критерий',
    'proportion_t': 'Одновыборочный t-критерий для доли',
    'paired_t': 'Парный t-критерий',
    'welch': 'Критерий Уэлча',
    'wilcoxon': 'Парный критерий Уилкоксона',
    'bootstrap': 'Бутстрэп',
    't_unavailable': 'T-test',
})
_NER_MICRO_F1 = frozenset({'ner_exact_match_micro_f1', 'ner_partial_match_micro_f1'})


def report_valtest_stat_significance(p_value: tp.Optional[float] = None,
                                     extra_samplers_keys: tp.Optional[tp.Sequence[str]] = None,
                                     data_type: str='test',
                                     semaphore_threshold: tp.Tuple[float, float]=(0.01, 0.05),
                                     figure: plt.Figure=None,
                                     is_info: bool=False,
                                     *,
                                     comparisons=None,
                                     primary_index=None,
                                     bootstrap_justification=None) -> tp.Dict[str, tp.Any]:
    '''
    Формирует отчёт.
    Параметры:
        p_value: Значение p-value
        extra_samplers_keys: Названия сравниваемых моделей
        data_type: Тип данных, на которых производится расчет метрики. Указывается имя атрибута семплера.
        semaphore_threshold: Границы светофора. Указываются в порядке возрастания
        figure: График с визуализацией доверительных интервалов
        is_info: True, если тест информативный
        comparisons: Результаты всех методов по методике GenAI
        primary_index: Индекс основного метода основной гипотезы
        bootstrap_justification: Обоснование выбора бутстрэпа
    Результат:
        Отчёт в формате llm_val.
    '''
    if comparisons is None:
        samplers_str = '' if not extra_samplers_keys else ' ' + ', '.join(extra_samplers_keys)
        color = 'gray' if is_info else semaphore_by_threshold(
            p_value, semaphore_threshold, greater_is_better=False, right_border_is_bigger=False,
        )
        table = pd.DataFrame({f'Значение p-value на {data_type}{samplers_str}': [p_value],
                              'Результат теста': [color]})
        plots = [figure] if figure is not None else []
    else:
        table, color = _significance_report_table(
            comparisons, primary_index, is_info, semaphore_threshold, bootstrap_justification,
        )
        plots = _plot_intervals(comparisons)
    return {'semaphore': color, 'result_dataframes': [table], 'result_plots': plots}


def valtest_stat_significance_genai(sampler: tp.Optional[tp.Union[Sampler, tp.Dict]],
                              scorer: tp.Optional[Scorer] = None,
                              metric_agg: str = 'single_mean',
                              data_type: str = 'test',
                              main_column: tp.Optional[str] = None,
                              value_threshold: float = 0.5,
                              extra_samplers: tp.Optional[tp.Dict[str, tp.Any]] = None,
                              same_questions: bool = False,
                              semaphore_threshold: tp.Tuple[float, float] = (0.01, 0.05),
                              bootstrap: bool = False,
                              bootstrap_iterations: int = 1000,
                              bootstrap_ci_type: str = 'percentile',
                              alternative: tp.Optional[str] = None,
                              exec_env: str = 'default',
                              random_state: tp.Optional[int] = None,
                              is_info: tp.Optional[bool] = None,
                              p_value: tp.Optional[float] = None,
                              calc_metric_fn: tp.Optional[tp.Callable] = None,
                              *,
                              metric_kind: tp.Optional[str] = None,
                              metric_thresholds: tp.Optional[tp.Mapping[str, float]] = None,
                              comparison_margin: float = 0.0,
                              id_column: tp.Optional[str] = None,
                              positive_label: tp.Any = 1,
                              methods: tp.Optional[tp.Sequence[str]] = None,
                              significance_level: tp.Optional[float] = None,
                              main_metric: tp.Optional[str] = None,
                              bootstrap_justification: tp.Optional[str] = None,
                              ner_exact_match: tp.Optional[bool] = None,
                              ner_ignore_repetitions: bool = False,
                              cached_significance_level: tp.Optional[float] = None,
                              comparisons: tp.Optional[tp.List[tp.Dict[str, tp.Any]]] = None,
                              cached_parameters: tp.Optional[tp.Dict[str, tp.Any]] = None,
                              cached_bootstrap_decision: tp.Optional[tp.Dict[str, tp.Any]] = None,
                              **kwargs) -> tp.Dict[str, tp.Dict[str, tp.Any]]:
    """Проверяет статистическую значимость по тесту 5.3.4 методики GenAI.

    Параметр metric_agg или metric_kind задаёт метрику accuracy, precision,
    recall, f1, single_mean или custom. Для пользовательской метрики
    используется ключ metric_agg в scorer или функция calc_metric_fn.
    Для метрик классификации передаётся одна строка на независимый объект
    с true_answer и model_answer либо со счётчиками TP, FP, FN и TN.
    Параметр positive_label задаёт положительный класс для бинарных меток
    с кодировкой, отличной от 0/1. Для Accuracy подходят и бинарные оценки.

    Для Precision, Recall и F1 в задачах NER можно передавать словари
    extracted и target и типы сущностей в entity_types семплера.
    Режим сопоставления задаётся через ner_exact_match и
    ner_ignore_repetitions. Если scorer рассчитывает известную метрику
    по собственной формуле, она обрабатывается как пользовательская.
    Параметр main_metric выбирает результат из нескольких выходов scorer,
    а metric_kind явно задаёт способ расчёта.

    Параметр value_threshold задаёт бизнес-порог, а metric_thresholds —
    дополнительные пороги метрик классификации. Для сравнения версий
    используются extra_samplers и comparison_margin. При парном сравнении
    укажите same_questions=True и общий id_column, если его нельзя
    определить из данных. Для сравнения средних двух версий по умолчанию
    используется нижняя альтернатива, для остальных сценариев — верхняя.
    Выбор метода сохраняет это направление. Параметр alternative задаёт
    направление основной гипотезы. Для дополнительных бизнес-порогов
    используется верхняя альтернатива. Второй порог основной метрики
    проверяется по той же формуле.

    Для каждой гипотезы проводятся расчёты основным методом и бутстрэпом.
    Аргумент bootstrap сохранён для совместимости вызовов. Параметр methods
    допускает дополнительные применимые критерии. При парном сравнении
    средних дополнительно приводится критерий Уилкоксона.
    При заданном significance_level отчёт содержит вывод по гипотезе.

    Итоговый светофор определяется по основному методу основной проверки.
    semaphore_threshold задаёт границы p-value (по умолчанию 0.01 и 0.05).
    При расхождении цветов bootstrap_justification передаёт обоснование
    выбора бутстрэпа валидатором. Явный is_info=True даёт серый светофор.
    Сохранённые результаты можно передать для оформления той же проверки.
    Скалярный p_value прежнего формата восстанавливает отчёт без семплера.
    """
    parameters = {
        'data_type': data_type, 'metric_agg': metric_agg, 'metric_kind': metric_kind, 'main_column': main_column,
        'main_metric': main_metric, 'value_threshold': value_threshold, 'baseline_names': list(extra_samplers or {}),
        'same_questions': same_questions, 'comparison_margin': comparison_margin, 'id_column': id_column,
        'positive_label': positive_label, 'metric_thresholds': dict(metric_thresholds or {}),
        'methods': [methods] if isinstance(methods, str) else list(methods or ()), 'alternative': alternative,
        'bootstrap_iterations': bootstrap_iterations, 'bootstrap_ci_type': bootstrap_ci_type,
        'random_state': random_state, 'ner_exact_match': ner_exact_match,
        'ner_ignore_repetitions': ner_ignore_repetitions, 'custom_metric': calc_metric_fn is not None,
    }
    if sampler is not None:
        metric_name = _metric_alias(metric_agg)
        ner = _significance_ner_matching(sampler, extra_samplers, metric_name, ner_exact_match, ner_ignore_repetitions)
        frames = _significance_frames(sampler, data_type, exec_env)
        baselines = {
            name: _significance_frames(sample, data_type, exec_env)
            for name, sample in (extra_samplers or {}).items()
        }
        try:
            parameters['input_signature'] = joblib_hash((frames, baselines, ner, scorer, calc_metric_fn))
        except (PicklingError, TypeError):
            # Эти входы можно рассчитать снова или показать сохранённый результат без семплера.
            pass
    if comparisons:
        has_primary = _primary_comparison_index(comparisons) is not None
        if sampler is None and significance_level not in (None, cached_significance_level):
            raise ValueError('Для изменения уровня значимости передайте sampler.')
        if sampler is None or (has_primary and 'input_signature' in parameters
                               and cached_parameters == parameters
                               and significance_level == cached_significance_level):
            info_mode = not has_primary if is_info is None else is_info
            decision = cached_bootstrap_decision or {}
            if (bootstrap_justification is None and not info_mode and has_primary
                    and tuple(decision.get('threshold', ())) == tuple(semaphore_threshold)):
                bootstrap_justification = decision.get('justification')
            return _significance_result(
                comparisons, is_info=info_mode, semaphore_threshold=semaphore_threshold,
                significance_level=cached_significance_level,
                bootstrap_justification=bootstrap_justification, parameters=cached_parameters,
                saved_decision=decision if has_primary else None,
            )
    if sampler is None:
        if p_value is None or bootstrap_justification is not None:
            raise ValueError('Для расчёта статистической значимости передайте sampler или сохранённые результаты.')
        intervals = {key: kwargs[key] for key in ('ci_low', 'ci_high', 'ci_low_99', 'ci_high_99') if key in kwargs}
        return {
            'report': report_valtest_stat_significance(
                p_value=p_value, extra_samplers_keys=list(extra_samplers or {}), data_type=data_type,
                semaphore_threshold=semaphore_threshold, is_info=True if is_info is None else is_info,
            ),
            'precomputed': {'p_value': p_value, **intervals},
        }
    accuracy_column = None if 'metric_value' in frames[0] else main_column
    scorer_metrics = getattr(scorer, 'metrics', {}) or {}
    score_key = metric_agg
    if calc_metric_fn is None and (metric_kind is None or normalize_metric_kind(metric_kind) == 'custom'):
        score_key = _scorer_metric_key(scorer_metrics, metric_agg, metric_name)
    kind = _significance_metric_kind(
        metric_kind, metric_name, scorer, scorer_metrics, score_key, calc_metric_fn, main_metric,
    )
    if kind == 'mean' and main_metric is not None and _uses_standard_scorer(
        scorer, scorer_metrics.get(score_key), kind, metric_name, main_metric, score_key,
    ):
        main_column = main_metric[len(score_key) + 1:]
    reference = comparison_margin if baselines else value_threshold
    metric = calc_metric_fn
    if metric is None and scorer is not None and kind == 'custom':
        metric = partial(_score_significance_metric, scorer=scorer, metric_agg=score_key,
                         data_type=data_type, main_column=main_column, main_metric=main_metric, ner=ner,
                         is_ner_micro_f1=metric_name in _NER_MICRO_F1)
    primary = {
        'label': metric_agg, 'kind': kind, 'reference': float(reference), 'metric': metric,
        'compare_versions': bool(baselines), 'main_column': main_column,
    }
    hypotheses = [primary, *_additional_hypotheses(primary, metric_name, metric_thresholds, accuracy_column)]
    comparisons = _compare_hypotheses(
        frames, baselines, hypotheses,
        paired=same_questions, id_column=id_column, positive_label=positive_label, ner=ner,
        alternative=alternative, methods=methods, iterations=bootstrap_iterations,
        ci_type=bootstrap_ci_type, random_state=random_state, significance_level=significance_level,
    )
    return _significance_result(
        comparisons, is_info=bool(is_info), semaphore_threshold=semaphore_threshold,
        significance_level=significance_level, bootstrap_justification=bootstrap_justification, parameters=parameters,
    )


def _significance_result(comparisons, *, is_info, semaphore_threshold, significance_level, bootstrap_justification,
                         parameters, saved_decision=None):
    primary_index = _primary_comparison_index(comparisons)
    report = report_valtest_stat_significance(
        comparisons=comparisons, primary_index=primary_index, is_info=is_info,
        semaphore_threshold=semaphore_threshold, bootstrap_justification=bootstrap_justification,
    )
    primary = comparisons[primary_index if primary_index is not None else 0]
    precomputed = {
        'p_value': primary['p_value'],
        'cached_significance_level': significance_level, 'comparisons': comparisons, 'cached_parameters': parameters,
    }
    decision = saved_decision
    if bootstrap_justification is not None:
        bootstrap = comparisons[_main_bootstrap_index(comparisons)]
        decision = {
            'justification': bootstrap_justification.strip(),
            'threshold': tuple(semaphore_threshold),
            'p_value': bootstrap['p_value'],
        }
    if decision:
        precomputed['cached_bootstrap_decision'] = decision
    if primary['interval_95'] is not None:
        precomputed['ci_low'], precomputed['ci_high'] = primary['interval_95']
        precomputed['ci_low_99'], precomputed['ci_high_99'] = primary['interval_99']
    return {'report': report, 'precomputed': precomputed}


def _additional_hypotheses(primary, metric_name, metric_thresholds, accuracy_column):
    for name, threshold in (metric_thresholds or {}).items():
        additional_kind = _metric_alias(name)
        if _is_primary_metric(additional_kind, primary['kind'], metric_name):
            yield dict(primary, label=name, reference=float(threshold), compare_versions=False)
            continue
        if additional_kind not in TERMS:
            raise ValueError(f'Неизвестная метрика классификации в metric_thresholds: {name!r}.')
        column = accuracy_column if additional_kind == 'accuracy' else None
        yield dict(
            label=name, kind=additional_kind, reference=float(threshold), metric=None,
            compare_versions=False, main_column=column,
        )


def _is_primary_metric(candidate, primary_kind, metric_name):
    if primary_kind == 'custom':
        return candidate == metric_name
    if candidate in TERMS or candidate == 'mean':
        return candidate == primary_kind
    return candidate == metric_name and (candidate not in _NER_MICRO_F1 or primary_kind == 'f1')


def _significance_frames(sampler, data_type, exec_env):
    data = sampler[data_type] if exec_env == 'sberds' or isinstance(sampler, dict) else getattr(sampler, data_type)
    return pd.DataFrame(data['y']), pd.DataFrame(data.get('X'))


def _metric_alias(name):
    return normalize_metric_kind(name).replace('ner_metrics_', 'ner_', 1)


def _scorer_metric_key(metrics, metric_agg, name):
    if metric_agg in metrics or (name not in TERMS and name not in _NER_MICRO_F1 and name != 'mean'):
        return metric_agg
    aliases = [key for key in metrics if _metric_alias(key) == name]
    if len(aliases) > 1:
        raise ValueError(f'Для {metric_agg!r} найдено несколько метрик scorer. Укажите точный ключ: {aliases}.')
    return aliases[0] if aliases else metric_agg


def _significance_metric_kind(explicit, name, scorer, scorer_metrics, score_key, metric, main_metric):
    if explicit is not None:
        kind = normalize_metric_kind(explicit)
        if kind not in TERMS and kind not in {'mean', 'custom'}:
            raise ValueError(f'Неизвестный тип метрики: {explicit!r}.')
        return kind
    if metric is not None:
        return 'custom'
    kind = 'f1' if name in _NER_MICRO_F1 else name
    if kind not in TERMS and kind != 'mean':
        return 'custom'
    configured = scorer_metrics.get(score_key)
    if configured is not None:
        return kind if _uses_standard_scorer(scorer, configured, kind, name, main_metric, score_key) else 'custom'
    if kind == 'mean' and len(scorer_metrics) == 1:
        (key, config), = scorer_metrics.items()
        accuracy = _metric_alias(key) == 'accuracy' and _uses_standard_scorer(
            scorer, config, 'accuracy', 'accuracy', main_metric, key,
        )
        return 'accuracy' if accuracy else kind
    return kind


def _uses_standard_scorer(scorer, configured, kind, name, main_metric, score_key):
    if not isinstance(configured, tp.Mapping):
        return False
    implementation = getattr(scorer.calc, '__func__', None)
    call = configured.get('call')
    if kind == 'mean':
        selector = f'{score_key}_'
        return (implementation is UniversalScorer.calc and call is METRICS['single_mean']['call']
                and configured.get('is_singlecol')
                and (main_metric is None or (main_metric.startswith(selector) and len(main_metric) > len(selector))))
    if configured.get('is_singlecol', True):
        return False
    if name in _NER_MICRO_F1:
        return (implementation is NerScorer.calc and call is NER_METRICS[name]['call']
                and main_metric in (None, 'micro_f1'))
    binary_metrics = {'accuracy': accuracy_score, 'precision': precision_score, 'recall': recall_score, 'f1': f1_score}
    return (implementation is BinaryClassScorer.calc and call is binary_metrics[kind]
            and main_metric in (None, score_key))


def _significance_ner_matching(sampler, extra_samplers, ner_key, exact_match, ignore_repetitions):
    entities = getattr(sampler, 'entity_types', None)
    if entities is not None:
        entities = tuple(entities)
        for baseline in (extra_samplers or {}).values():
            baseline_types = getattr(baseline, 'entity_types', None)
            if baseline_types is not None and set(entities) != set(baseline_types):
                raise ValueError('Для сравнения версий NER должны использоваться одинаковые типы сущностей.')
    if exact_match is None:
        exact_match = ner_key != 'ner_partial_match_micro_f1'
    return dict(entity_types=entities, exact=exact_match, ignore_repetitions=ignore_repetitions)


def _score_significance_metric(rows, scorer, metric_agg, data_type, main_column, main_metric, ner, is_ner_micro_f1):
    sample = SimpleNamespace(**{data_type: {'y': rows}}, entity_types=ner['entity_types'])
    values = scorer.calc(sampler=sample, data_type=data_type, metric_name=metric_agg)
    if main_metric is not None:
        if main_metric not in values:
            raise ValueError(f'Scorer не вернул указанную метрику {main_metric!r}.')
        return float(values[main_metric])
    if metric_agg in values:
        return float(values[metric_agg])
    if is_ner_micro_f1 and 'micro_f1' in values:
        return float(values['micro_f1'])
    key = f'{metric_agg}_{main_column}'
    if key in values:
        return float(values[key])
    if len(values) == 1:
        return float(next(iter(values.values())))
    raise ValueError(f'Scorer не вернул единственное значение для метрики {metric_agg!r}.')


def normalize_metric_kind(name):
    """Приводит поддерживаемые названия метрик к единому виду и сохраняет ключи пользовательских метрик."""
    name = name.strip().lower().replace('-', '_')
    return METRIC_ALIASES.get(name, name)


def _ids(y, x, column):
    if column in y:
        return pd.Index(y[column])
    if column == y.index.name:
        return y.index
    if column in x and x.index.equals(y.index):
        return pd.Index(x[column])
    return None


def _align(a, b, id_column):
    y_a, x_a = a
    y_b, x_b = b
    if id_column:
        candidates = (id_column,)
    else:
        shared_index = (y_a.index.name,) if y_a.index.name and y_a.index.name == y_b.index.name else ()
        candidates = (*shared_index, *ID_COLUMNS)
    for column in candidates:
        ids_a, ids_b = _ids(y_a, x_a, column), _ids(y_b, x_b, column)
        if ids_a is None or ids_b is None:
            continue
        if ids_a.hasnans or ids_b.hasnans or not ids_a.is_unique or not ids_b.is_unique:
            if not id_column and column == 'question':
                continue
            raise ValueError(f'Идентификатор {column!r} должен быть уникальным и непустым в обеих выборках.')
        positions = ids_b.get_indexer(ids_a)
        if len(ids_a) != len(ids_b) or (positions < 0).any():
            raise ValueError(f'Наборы идентификаторов {column!r} в парных выборках различаются.')
        return y_a.reset_index(drop=True), y_b.iloc[positions].reset_index(drop=True)
    raise ValueError('Для парного сравнения нужен общий идентификатор объекта. Укажите id_column.')


def _classification_rows(frame, kind, main_column, positive_label, ner):
    lookup = {str(column).lower(): column for column in frame}
    required = COUNT_COLUMNS if kind == 'accuracy' else COUNT_COLUMNS[:3]
    if all(column in lookup for column in required):
        rows = frame[[lookup[column] for column in required]].copy()
        rows.columns = list(required)
        rows = rows.apply(pd.to_numeric)
        valid = rows.dropna().to_numpy(dtype=float)
        if not np.isfinite(valid).all() or (valid < 0).any() or (valid != np.floor(valid)).any():
            raise ValueError('Счётчики TP, FP, FN и TN должны быть конечными неотрицательными целыми.')
        return rows.reindex(columns=COUNT_COLUMNS, fill_value=0)
    if kind != 'accuracy' and {'extracted', 'target'} <= set(frame):
        return _ner_rows(frame, ner)
    if {'true_answer', 'model_answer'} <= set(frame):
        return _counts_from_labels(frame['true_answer'], frame['model_answer'], kind, positive_label)
    column = main_column or 'metric_value'
    if kind == 'accuracy' and column in frame:
        scores = pd.to_numeric(frame[column])
        if scores.dropna().isin((0, 1)).all():
            return _accuracy_rows(scores)
    raise ValueError(f'Для {kind} нужны пообъектные счётчики или true_answer и model_answer.')


def _accuracy_rows(scores):
    return pd.DataFrame({'tp': scores, 'fp': 1 - scores, 'fn': 0, 'tn': 0})


def _counts_from_labels(truth, prediction, kind, positive_label):
    valid = truth.notna() & prediction.notna()
    if kind == 'accuracy':
        return _accuracy_rows(truth.eq(prediction).astype('Int64').where(valid))
    labels = pd.unique(pd.concat([truth[valid], prediction[valid]], ignore_index=True))
    if len(labels) > 2 or (len(labels) == 2 and positive_label not in labels):
        raise ValueError(
            'Для бинарной метрики укажите positive_label. Для другой агрегации используйте счётчики или custom.'
        )
    actual, predicted = truth.eq(positive_label), prediction.eq(positive_label)
    rows = pd.DataFrame(
        {'tp': actual & predicted, 'fp': ~actual & predicted, 'fn': actual & ~predicted, 'tn': ~actual & ~predicted}
    )
    return rows.astype('Int64').where(valid, axis=0)


def _ner_rows(frame, matching):
    counts = []
    for predicted, target in frame[['extracted', 'target']].itertuples(index=False, name=None):
        values = (predicted, target)
        missing = [pd.api.types.is_scalar(value) and pd.isna(value) for value in values]
        if any(not absent and not isinstance(values[index], dict) for index, absent in enumerate(missing)):
            raise ValueError('Для NER колонки extracted и target должны содержать словари типов сущностей.')
        counts.append((np.nan,) * 4 if any(missing) else _entity_counts(predicted, target, matching))
    return pd.DataFrame(counts, index=frame.index, columns=COUNT_COLUMNS)


def _entity_counts(predicted, target, matching):
    if not matching['exact']:
        predicted, target = map(split_entities_by_words, (predicted, target))
    labels = matching['entity_types'] if matching['entity_types'] is not None else predicted.keys() | target.keys()
    tp = fp = fn = 0
    for label in labels:
        a, b = predicted.get(label, ()), target.get(label, ())
        if matching['ignore_repetitions']:
            a, b = set(a), set(b)
        a, b = Counter(a), Counter(b)
        tp += sum((a & b).values())
        fp += sum((a - b).values())
        fn += sum((b - a).values())
    return tp, fp, fn, 0


def _mean_rows(frame, column, id_column):
    if column is not None:
        values = pd.to_numeric(frame[column])
    elif 'metric_value' in frame:
        values = pd.to_numeric(frame['metric_value'])
    else:
        identifiers = ID_COLUMNS if id_column is None else (*ID_COLUMNS, id_column)
        candidates = frame.drop(columns=list(identifiers), errors='ignore')
        if not len(candidates.columns):
            raise ValueError('Укажите main_column с пообъектной оценкой для метрики single_mean.')
        numeric = candidates.apply(pd.to_numeric)
        values = numeric.iloc[:, 0] if numeric.shape[1] == 1 else numeric.mean(axis=1, skipna=False)
    if not np.isfinite(values.dropna().to_numpy(dtype=float)).all():
        raise ValueError('Пообъектные оценки должны быть конечными.')
    return values.to_frame('score')


def _use_rows(frame, kind, main_column, positive_label, ner, id_column):
    if kind in TERMS:
        return _classification_rows(frame, kind, main_column, positive_label, ner)
    if kind == 'mean':
        return _mean_rows(frame, main_column, id_column)
    return frame


def _valid_rows(frame, kind, main_column):
    if kind in TERMS or kind == 'mean':
        return frame.notna().all(axis=1)
    if main_column is not None:
        return frame[main_column].notna()
    return pd.Series(True, index=frame.index)


def _validate_independent_ids(sample, valid, id_column):
    index_name = sample[0].index.name
    named_index = (index_name,) if index_name is not None else ()
    candidates = (id_column,) if id_column is not None else (*OBJECT_ID_COLUMNS, *named_index)
    for column in candidates:
        ids = _ids(*sample, column)
        if ids is None:
            continue
        used_ids = ids[valid.to_numpy(dtype=bool)]
        if used_ids.hasnans or not used_ids.is_unique:
            raise ValueError(f'Идентификатор {column!r} должен быть уникальным и непустым в каждой выборке.')
        return
    if id_column is not None:
        raise ValueError(f'Идентификатор {id_column!r} отсутствует или не сопоставлен с оценками.')


def _samples(a, b, paired, kind, main_column, id_column, positive_label, ner):
    raw_a, raw_b = _align(a, b, id_column) if paired else (a[0], None if b is None else b[0])
    rows_a = _use_rows(raw_a, kind, main_column, positive_label, ner, id_column)
    valid_a = _valid_rows(rows_a, kind, main_column)
    if not paired:
        _validate_independent_ids(a, valid_a, id_column)
    if raw_b is None:
        return rows_a.loc[valid_a], None
    rows_b = _use_rows(raw_b, kind, main_column, positive_label, ner, id_column)
    valid_b = _valid_rows(rows_b, kind, main_column)
    if not paired:
        _validate_independent_ids(b, valid_b, id_column)
        return rows_a.loc[valid_a], rows_b.loc[valid_b]
    valid = valid_a & valid_b
    if kind in TERMS:
        for target in ('true_answer', 'target'):
            if (
                target in raw_a
                and target in raw_b
                and not raw_a.loc[valid, target].eq(raw_b.loc[valid, target]).fillna(False).all()
            ):
                raise ValueError('Эталонные метки различаются между выровненными объектами.')
    return rows_a.loc[valid], rows_b.loc[valid]


def _ratio(counts, kind):
    numerator, denominator = TERMS[kind]
    total = counts.to_numpy(dtype=float).sum(axis=0)
    trials = total @ denominator
    if trials == 0:
        raise FloatingPointError(f'Нулевой знаменатель метрики {kind}.')
    return float((total @ numerator) / trials)


def _centered_scores(scores, offset):
    if pd.api.types.is_integer_dtype(scores) and isinstance(offset, (int, np.integer)):
        return (scores.to_numpy(dtype=object) - int(offset)).astype(float)
    return scores.to_numpy(dtype=float) - float(offset)


def _mean(rows):
    scores = rows['score']
    offset = scores.iloc[0]
    return float(offset + _centered_scores(scores, offset).mean())


def _mean_difference(a, b):
    offset = b['score'].iloc[0]
    return float(_centered_scores(a['score'], offset).mean() - _centered_scores(b['score'], offset).mean())


def _finite_metric(rows, metric):
    value = float(metric(rows))
    if not np.isfinite(value):
        raise FloatingPointError('Значение метрики не определено.')
    return value


def _binomial_trials(frame, kind):
    numerator, denominator = TERMS[kind]
    counts = frame.to_numpy(dtype=float)
    return (counts @ numerator).astype(int), (counts @ denominator).astype(int)


def _exact_method_is_valid(comparison, kind):
    _, trials_a = _binomial_trials(comparison['a'], kind)
    if (trials_a > 1).any():
        return False
    if comparison['b'] is None:
        return True
    _, trials_b = _binomial_trials(comparison['b'], kind)
    if comparison['reference'] != 0 or (trials_b > 1).any():
        return False
    return not comparison['paired'] or np.array_equal(trials_a, trials_b)


def _default_method(kind, compare_versions, paired):
    if kind == 'f1' or (kind == 'precision' and paired):
        return 'delta'
    if kind in TERMS:
        if not compare_versions:
            return 'proportion_t'
        return 'paired_t' if paired else 'fisher'
    if kind == 'mean':
        if not compare_versions:
            return 'student'
        return 'paired_t' if paired else 'welch'
    return 't_unavailable'


def _method_selection(default, requested, several_hypotheses, kind):
    selected = (default, 'bootstrap')
    if default == 'paired_t' and kind == 'mean':
        selected += ('wilcoxon',)
    optional = {'proportion_t': 'binomial', 'paired_t': 'mcnemar'}.get(default) if kind in TERMS else None
    if optional in requested:
        selected += (optional,)
    if not several_hypotheses:
        invalid = next((method for method in requested if method not in selected), None)
        if invalid is not None:
            raise ValueError(f'Метод {invalid!r} не соответствует метрике {kind!r} и режиму сравнения.')
    return selected


def _require_bootstrap_support(comparison, kind):
    for name, frame in (('A', comparison['a']), ('B', comparison['b'])):
        if frame is not None:
            _, trials = _binomial_trials(frame, kind)
            if np.count_nonzero(trials) < 2:
                raise FloatingPointError(
                    f'Для бутстрэпа {kind} у модели {name} нужно не менее двух объектов с ненулевым знаменателем.'
                )


def _bootstrap_samples(a, iterations, rng, b=None, *, paired=False):
    take_a = a.iloc if isinstance(a, (pd.Series, pd.DataFrame)) else a
    for _ in range(iterations):
        index_a = rng.integers(len(a), size=len(a))
        if b is None:
            yield take_a[index_a], None
        else:
            index_b = index_a if paired else rng.integers(len(b), size=len(b))
            yield take_a[index_a], b.iloc[index_b]


def _resample(comparison, iterations, rng, statistic, *, kind=None):
    if kind in TERMS:
        _require_bootstrap_support(comparison, kind)
    samples = _bootstrap_samples(comparison['a'], iterations, rng, comparison['b'], paired=comparison['paired'])
    draws = []
    for a, b in samples:
        try:
            draws.append(statistic(a, b))
        except FloatingPointError:
            continue
    undefined = iterations - len(draws)
    if undefined:
        raise FloatingPointError(f'{undefined} из {iterations} бутстрэп-выборок дали неопределённую метрику.')
    return np.asarray(draws)


def _inference(p_value, estimate, ci_95, ci_99, note=''):
    return {'p_value': p_value, 'estimate': estimate, 'ci_95': ci_95, 'ci_99': ci_99, 'note': note}


def _intervals(estimate, scale, quantile):
    return tuple((estimate - scale * quantile(level), estimate + scale * quantile(level)) for level in (0.975, 0.995))


def _bootstrap_interval(draws, estimate, tail_probability, ci_type, *, ddof):
    upper_probability = 1 - tail_probability
    if ci_type == 'normal':
        width = stats.norm.ppf(upper_probability) * np.std(draws, ddof=ddof)
        return estimate - width, estimate + width
    low, high = np.quantile(draws, (tail_probability, upper_probability))
    if ci_type == 'basic':
        return 2 * estimate - high, 2 * estimate - low
    if ci_type == 'percentile':
        return low, high
    raise ValueError(f'Неизвестный тип доверительного интервала: {ci_type!r}.')


def _bootstrap_intervals(draws, estimate, ci_type):
    return tuple(_bootstrap_interval(draws, estimate, tail, ci_type, ddof=1) for tail in (0.025, 0.005))


def _at_reference(value, reference):
    return np.isclose(value, reference, rtol=ROUNDING_TOLERANCE, atol=0.0)


def _tail(draws, reference, alternative):
    ties = _at_reference(draws, reference)
    lower = float(np.mean((draws < reference) | ties))
    upper = float(np.mean((draws > reference) | ties))
    if alternative == 'two-sided':
        return min(1.0, 2 * min(lower, upper))
    return lower if alternative == 'greater' else upper


def _difference(statistic, a, b):
    value_a = statistic(a)
    return value_a if b is None else value_a - statistic(b)


def _estimate_difference(comparison):
    return _difference(comparison['statistic'], comparison['a'], comparison['b'])


def _bootstrap(comparison, kind, iterations, rng, ci_type):
    statistic = partial(_difference, comparison['statistic'])
    if kind == 'mean' and comparison['b'] is not None:
        statistic = _paired_mean_difference if comparison['paired'] else _mean_difference
    estimate = statistic(comparison['a'], comparison['b'])
    draws = _resample(comparison, iterations, rng, statistic, kind=kind)
    note = f'Эмпирическая доля по {iterations} бутстрэп-выборкам.'
    return _inference(
        _tail(draws, comparison['reference'], comparison['alternative']),
        estimate,
        *_bootstrap_intervals(draws, estimate, ci_type),
        note,
    )


def _exact(comparison, kind, method):
    if not _exact_method_is_valid(comparison, kind):
        raise FloatingPointError('Точный критерий неприменим при этом пороге или структуре наблюдений.')
    estimate = _estimate_difference(comparison)
    successes_a, trials_a = _binomial_trials(comparison['a'], kind)
    if method == 'binomial':
        result = stats.binomtest(
            int(successes_a.sum()), int(trials_a.sum()), p=comparison['reference'], alternative=comparison['alternative']
        )
        two_sided = stats.binomtest(result.k, result.n)
        intervals = [tuple(two_sided.proportion_ci(level)) for level in (0.95, 0.99)]
        return _inference(result.pvalue, estimate, *intervals)
    successes_b, trials_b = _binomial_trials(comparison['b'], kind)
    if method == 'mcnemar':
        n10 = int(np.sum(successes_a > successes_b))
        n01 = int(np.sum(successes_a < successes_b))
        p_value = stats.binomtest(n10, n10 + n01, alternative=comparison['alternative']).pvalue if n10 + n01 else 1.0
    else:
        table = [
            [successes.sum(), trials.sum() - successes.sum()]
            for successes, trials in ((successes_a, trials_a), (successes_b, trials_b))
        ]
        p_value = stats.fisher_exact(table, alternative=comparison['alternative']).pvalue
    return _inference(
        p_value, estimate, None, None,
        'Доверительный интервал для разности долей приведён в строке бутстрэпа при наличии расчёта.',
    )


def _t_inference(estimate, reference, alternative, error, df):
    if not np.isfinite(error) or error <= 0:
        raise FloatingPointError('t-критерий не определён при нулевой или неопределённой стандартной ошибке.')
    t_score = (estimate - reference) / error
    p_value = {
        'greater': stats.t.sf(t_score, df),
        'less': stats.t.cdf(t_score, df),
        'two-sided': 2 * stats.t.sf(abs(t_score), df),
    }[alternative]
    return _inference(p_value, estimate, *_intervals(estimate, error, partial(stats.t.ppf, df=df)))


def _proportion_t(comparison, kind):
    successes, trials = _binomial_trials(comparison['a'], kind)
    if (trials > 1).any():
        raise FloatingPointError('t-критерий для доли требует не более одного испытания на независимый объект.')
    if comparison['paired']:
        other_successes, other_trials = _binomial_trials(comparison['b'], kind)
        if not np.array_equal(trials, other_trials):
            raise FloatingPointError('Парный t-критерий требует одинакового набора испытаний у обеих моделей.')
        scores = (successes - other_successes)[trials == 1]
    else:
        scores = successes[trials == 1]
    if len(scores) < 2:
        raise FloatingPointError(f'Для t-критерия {kind} нужно не менее двух испытаний с ненулевым знаменателем.')
    return _t_inference(
        float(scores.mean()), comparison['reference'], comparison['alternative'], stats.sem(scores), len(scores) - 1
    )


def _influence(frame, kind):
    numerator, denominator = map(np.asarray, TERMS[kind])
    values = frame.to_numpy(dtype=float)
    mean = values.mean(axis=0)
    scale = mean @ denominator
    if scale == 0:
        raise FloatingPointError(f'Нулевой знаменатель метрики {kind}.')
    gradient = (numerator - ((mean @ numerator) / scale) * denominator) / scale
    return (values - mean) @ gradient


def _delta(comparison, kind):
    estimate = _estimate_difference(comparison)
    a = _influence(comparison['a'], kind)
    b = _influence(comparison['b'], kind) if comparison['b'] is not None else None
    if comparison['paired']:
        variance = np.var(a - b, ddof=1) / len(a)
    else:
        variance = np.var(a, ddof=1) / len(a)
        if b is not None:
            variance += np.var(b, ddof=1) / len(b)
    error = np.sqrt(variance)
    if not np.isfinite(error) or error <= np.finfo(float).eps:
        raise FloatingPointError('Стандартная ошибка дельта-метода равна нулю или не определена.')
    z_score = (estimate - comparison['reference']) / error
    tails = {
        'greater': stats.norm.sf(z_score),
        'less': stats.norm.cdf(z_score),
        'two-sided': 2 * stats.norm.sf(abs(z_score)),
    }
    return _inference(float(tails[comparison['alternative']]), estimate, *_intervals(estimate, error, stats.norm.ppf))


def _paired_differences(a, b):
    left, right = a['score'], b['score']
    if pd.api.types.is_integer_dtype(left) and pd.api.types.is_integer_dtype(right):
        return (left.to_numpy(dtype=object) - right.to_numpy(dtype=object)).astype(float)
    return left.to_numpy(dtype=float) - right.to_numpy(dtype=float)


def _median_difference(a, b):
    return float(np.median(_paired_differences(a, b)))


def _paired_mean_difference(a, b):
    return float(np.mean(_paired_differences(a, b)))


def _mean_test(comparison, method, iterations, rng, ci_type):
    reference, alternative = comparison['reference'], comparison['alternative']
    if method == 'paired_t':
        differences = _paired_differences(comparison['a'], comparison['b'])
        offset = differences[0]
        centered = differences - offset
        return _t_inference(
            float(offset + centered.mean()), reference, alternative, stats.sem(centered), len(differences) - 1
        )
    if method == 'wilcoxon':
        paired_differences = _paired_differences(comparison['a'], comparison['b'])
        ties = _at_reference(paired_differences, reference)
        differences = np.where(ties, 0.0, paired_differences - reference)
        p_value = stats.wilcoxon(differences, alternative=alternative).pvalue if np.any(differences) else 1.0
        estimate = float(np.median(paired_differences))
        draws = _resample(comparison, iterations, rng, _median_difference)
        return _inference(
            p_value, estimate, *_bootstrap_intervals(draws, estimate, ci_type),
            'Доверительный интервал медианы парных разностей оценён бутстрэпом.',
        )
    a = comparison['a']['score']
    if method == 'welch':
        b = comparison['b']['score']
        offset = b.iloc[0]
        left, right = _centered_scores(a, offset), _centered_scores(b, offset)
        error = np.hypot(stats.sem(left - left[0]), stats.sem(right))
        estimate = float(left.mean() - right.mean())
    else:
        offset = a.iloc[0]
        left = _centered_scores(a, offset)
        error = stats.sem(left)
        estimate = float(offset + left.mean())
    if not np.isfinite(error) or error == 0:
        raise FloatingPointError('t-критерий не определён при нулевой стандартной ошибке.')
    if method == 'welch':
        result = stats.ttest_ind(left - reference, right, equal_var=False, alternative=alternative)
    else:
        result = stats.ttest_1samp(left, reference - float(offset), alternative=alternative)
    return _inference(result.pvalue, estimate, *_intervals(estimate, error, partial(stats.t.ppf, df=result.df)))


def _run_method(comparison, kind, method, iterations, rng, ci_type):
    if method == 't_unavailable':
        raise FloatingPointError('Для агрегации этой метрики методика предусматривает бутстрэп по объектам.')
    if method == 'bootstrap':
        return _bootstrap(comparison, kind, iterations, rng, ci_type)
    if method == 'delta':
        return _delta(comparison, kind)
    if method in {'binomial', 'mcnemar', 'fisher'}:
        return _exact(comparison, kind, method)
    if kind in TERMS:
        return _proportion_t(comparison, kind)
    return _mean_test(comparison, method, iterations, rng, ci_type)


def _evaluate(comparison, kind, methods, iterations, rng, ci_type):
    n = len(comparison['a']) if comparison['b'] is None else min(len(comparison['a']), len(comparison['b']))
    for method in methods:
        if method == 'bootstrap' and n < 2:
            yield method, None, 'Для бутстрэпа требуется не менее двух наблюдений в каждой выборке.'
            continue
        if method not in {'bootstrap', 't_unavailable'} and n < MIN_OBSERVATIONS:
            yield method, None, 'Недостаточно наблюдений: требуется N > 100 в каждой выборке.'
            continue
        try:
            result = _run_method(comparison, kind, method, iterations, rng, ci_type)
        except FloatingPointError as error:
            yield method, None, str(error)
        else:
            yield method, result, result['note']


def _metric_value(frame, statistic):
    try:
        return statistic(frame) if frame is not None and len(frame) else None
    except FloatingPointError:
        return None


def _plot_intervals(results):
    eligible = [row for row in results if row['interval_95'] is not None]
    if not eligible:
        return []
    fig, axes = plt.subplots(len(eligible), 1, figsize=(8, 1.8 * len(eligible)), squeeze=False)
    for index, row in enumerate(eligible):
        ax = axes[index, 0]
        if row['interval_99'] is not None:
            ax.hlines(0, *row['interval_99'], color='tab:blue', alpha=0.45, linewidth=1, label='99% ДИ')
        low, high = row['interval_95']
        ax.hlines(0, low, high, color='tab:blue', linewidth=3, label='95% ДИ')
        ax.plot(row['estimate'], 0, 'o', label='Оценка')
        ax.axvline(row['reference'], color='gray', linestyle='--', label='Граница H₀')
        ax.set_title(f'{row["metric"]} · {row["comparison"]} · {row["method"]}', fontsize=10)
        ax.set_yticks([])
        ax.legend(loc='upper right', fontsize=8)
    fig.tight_layout()
    return [fig]


def _p_value_color(p_value, threshold):
    if p_value is None or not np.isfinite(p_value):
        return 'gray'
    return semaphore_by_threshold(p_value, threshold, greater_is_better=False, right_border_is_bigger=False)


def _main_bootstrap_index(results):
    return next(
        (i for i, row in enumerate(results) if row.get('is_main_comparison') and row['method_id'] == 'bootstrap'),
        None,
    )


def _primary_comparison_index(results):
    return next(
        (i for i, row in enumerate(results) if row.get('is_main_comparison') and row.get('is_primary')),
        None,
    )


def _semaphore_basis(results, colors, primary_index, justification):
    bootstrap_index = _main_bootstrap_index(results)
    primary_color = colors[primary_index]
    bootstrap_color = 'gray' if bootstrap_index is None else colors[bootstrap_index]
    disagreement = 'gray' not in (primary_color, bootstrap_color) and primary_color != bootstrap_color
    if justification is not None:
        if not isinstance(justification, str) or not justification.strip():
            raise ValueError('Укажите обоснование, почему бутстрэп более показателен для метрики.')
        if not disagreement:
            raise ValueError('Выбор бутстрэпа возможен, когда оба метода дают разные светофоры основной проверки.')
        return bootstrap_index, 'Бутстрэп выбран валидатором', disagreement
    basis = 'Основной метод' if primary_color != 'gray' else 'Основная оценка недоступна'
    return primary_index, basis, disagreement


def _significance_report_table(results, primary_index, is_info, semaphore_threshold, bootstrap_justification):
    rows = pd.DataFrame(
        {
            'Метрика': row['metric'],
            'Сравнение': row['comparison'],
            'Критерий': row['method'],
            'Оцениваемая величина': row['effect'],
            'Альтернатива': row['alternative'],
            'N A': row['n_a'],
            'N B': row['n_b'],
            'Метрика A': row['metric_a'],
            'Метрика B': row['metric_b'],
            'Оценка': row['estimate'],
            'Граница H₀': row['reference'],
            'p-value': row['p_value'],
            '95% ДИ': _interval_text(row['interval_95']),
            '99% ДИ': _interval_text(row['interval_99']),
            'Вывод': row['conclusion'],
            'Обоснование': row['justification'],
            'Комментарий': row['comment'],
        }
        for row in results
    )
    rows = rows.astype(object).where(rows.notna(), None)
    color = 'gray'
    if bootstrap_justification is not None and (is_info or primary_index is None):
        raise ValueError('Выбор бутстрэпа требует обычного режима и результата основного критерия.')
    if not is_info:
        low, high = semaphore_threshold
        if not 0 <= low < high <= 1:
            raise ValueError('Границы светофора должны удовлетворять условию 0 ≤ low < high ≤ 1.')
        colors = [_p_value_color(row['p_value'], semaphore_threshold) for row in results]
        rows['Результат теста'] = colors
        if primary_index is None:
            basis_index, basis, disagreement = 0, 'Сохранённый результат без основного критерия', False
        else:
            basis_index, basis, disagreement = _semaphore_basis(
                results, colors, primary_index, bootstrap_justification,
            )
        color = colors[basis_index]
        rows['Основание итогового светофора'] = None
        rows.at[basis_index, 'Основание итогового светофора'] = basis
        if disagreement:
            justification = rows.at[primary_index, 'Обоснование']
            comparison = 'Основной метод и бутстрэп дают разные светофоры.'
            rows.at[primary_index, 'Обоснование'] = f'{justification} {comparison}' if justification else comparison
        if bootstrap_justification is not None:
            rows.at[basis_index, 'Обоснование'] = bootstrap_justification.strip()
    return rows, color


def _interval_text(interval):
    return None if interval is None else f'[{interval[0]:.6g}, {interval[1]:.6g}]'


def _validate_options(alternative, significance_level, iterations, ci_type):
    if alternative not in {None, 'greater', 'less', 'two-sided'}:
        raise ValueError(f'Неизвестное направление сравнения: {alternative!r}.')
    if significance_level is not None and not 0 < significance_level < 1:
        raise ValueError('Уровень значимости должен находиться между 0 и 1.')
    if iterations < 2 or ci_type not in {'percentile', 'basic', 'normal'}:
        raise ValueError('Для бутстрэпа нужны минимум две итерации и поддерживаемый тип интервала.')


def _statistic_for_hypothesis(hypothesis):
    kind, reference = hypothesis['kind'], hypothesis['reference']
    proportion_threshold = not hypothesis['compare_versions'] and kind in TERMS
    if not np.isfinite(reference) or (proportion_threshold and not 0 <= reference <= 1):
        raise ValueError(f"Недопустимый порог для метрики {hypothesis['label']!r}: {reference}.")
    statistic = partial(_ratio, kind=kind) if kind in TERMS else _mean if kind == 'mean' else hypothesis['metric']
    if statistic is None:
        raise ValueError(f"Для метрики {hypothesis['label']!r} укажите scorer или calc_metric_fn.")
    return partial(_finite_metric, metric=statistic)


def _compare_hypotheses(
    a,
    baselines,
    hypotheses,
    *,
    paired,
    id_column,
    positive_label,
    ner,
    alternative,
    methods,
    iterations,
    ci_type,
    random_state,
    significance_level,
):
    """Проверяет заданные гипотезы и возвращает результаты каждого метода."""
    _validate_options(alternative, significance_level, iterations, ci_type)
    if isinstance(methods, str):
        methods = (methods,)
    methods = tuple(dict.fromkeys(methods or ()))
    if set(methods) - METHOD_NAMES.keys():
        raise ValueError('methods содержит неизвестный статистический критерий.')
    results = []
    rng = np.random.default_rng(0 if random_state is None else random_state)
    for index, hypothesis in enumerate(hypotheses):
        kind, reference = hypothesis['kind'], hypothesis['reference']
        statistic = _statistic_for_hypothesis(hypothesis)
        is_paired = paired and hypothesis['compare_versions']
        default = _default_method(kind, hypothesis['compare_versions'], is_paired)
        selected = _method_selection(default, methods, len(hypotheses) > 1, kind)
        direction = 'less' if kind == 'mean' and hypothesis['compare_versions'] else 'greater'
        if index == 0 and alternative is not None:
            direction = alternative
        pairs = baselines.items() if hypothesis['compare_versions'] else (('Бизнес-порог', None),)
        for name, b in pairs:
            rows_a, rows_b = _samples(a, b, is_paired, kind, hypothesis['main_column'], id_column, positive_label, ner)
            comparison = {
                'a': rows_a, 'b': rows_b, 'paired': is_paired, 'statistic': statistic,
                'reference': reference, 'alternative': direction,
            }
            group = _result_rows(
                hypothesis['label'], name, comparison, kind, selected, iterations, rng, ci_type, significance_level
            )
            if not results:
                group[0]['is_primary'] = True
                for row in group:
                    row['is_main_comparison'] = True
            results.extend(group)
    return results


def _result_rows(label, name, comparison, kind, methods, iterations, rng, ci_type, alpha):
    value_a = _metric_value(comparison['a'], comparison['statistic'])
    value_b = _metric_value(comparison['b'], comparison['statistic'])
    alternative = {'greater': '>', 'less': '<', 'two-sided': '≠'}[comparison['alternative']]
    parameter = 'A' if comparison['b'] is None else 'A − B'
    rows = []
    for method, result, note in _evaluate(comparison, kind, methods, iterations, rng, ci_type):
        ci_95 = None if result is None else result['ci_95']
        ci_99 = None if result is None else result['ci_99']
        rows.append(
            {
                'metric': label,
                'comparison': name,
                'method': METHOD_NAMES[method],
                'method_id': method,
                'effect': _effect_name(comparison, kind, method),
                'n_a': len(comparison['a']),
                'n_b': None if comparison['b'] is None else len(comparison['b']),
                'metric_a': value_a,
                'metric_b': value_b,
                'reference': comparison['reference'],
                'alternative': f"{parameter} {alternative} {comparison['reference']:g}",
                'estimate': None if result is None else float(result['estimate']),
                'p_value': None if result is None else float(result['p_value']),
                'interval_95': None if ci_95 is None else tuple(map(float, ci_95)),
                'interval_99': None if ci_99 is None else tuple(map(float, ci_99)),
                'conclusion': _conclusion(result, alpha),
                'justification': None,
                'comment': note,
            }
        )
    rows[0]['justification'] = _method_justification(rows[:2], alpha)
    return rows


def _effect_name(comparison, kind, method):
    if method == 'wilcoxon':
        return 'Медиана парных разностей'
    if comparison['paired'] and kind == 'mean':
        return 'Средняя парная разность'
    return 'Значение метрики' if comparison['b'] is None else 'Разность метрик'


def _method_justification(rows, alpha):
    available = [row for row in rows if row['p_value'] is not None]
    if not available:
        return 'Для выбранных методов p-value недоступны. Причины указаны в комментариях.'
    if len(available) < len(rows):
        return 'Один из методов недоступен. Причина указана в комментарии к методу.'
    if alpha is None:
        return 'Методы оценивают одну величину. Для общего решения по H₀ укажите уровень значимости.'
    rejected = {row['p_value'] < alpha for row in available}
    if len(rejected) > 1:
        return f'При α={alpha:g} основной метод и бутстрэп дают разные решения по H₀.'
    decision = 'отклоняют' if rejected == {True} else 'не отклоняют'
    return f'Оба метода {decision} H₀ при α={alpha:g}.'


def _conclusion(result, alpha):
    if result is None or alpha is None:
        return None
    return f'H₀ отклоняется при α={alpha:g}.' if result['p_value'] < alpha else f'H₀ не отклоняется при α={alpha:g}.'


def valtest_stat_significance(sampler: tp.Union[Sampler, tp.Dict],
                              scorer: tp.Optional[Scorer],
                              metric_agg: str,
                              data_type: str='test',
                              main_column: tp.Optional[str]=None,
                              value_threshold: float=0.5,
                              extra_samplers: tp.Optional[tp.Dict[str, tp.Any]]=None,
                              same_questions: bool=False,
                              semaphore_threshold: tp.Tuple[float, float]=(0.01, 0.05),
                              bootstrap: bool=False,
                              bootstrap_iterations: int=1000,
                              bootstrap_ci_type: str='percentile',
                              alternative: str='greater',
                              exec_env: str='default',
                              random_state: tp.Optional[int]=None,
                              is_info: bool=False,
                              p_value: tp.Optional[float]=None,
                              calc_metric_fn: tp.Optional[tp.Callable]=None,
                              **kwargs) -> tp.Dict[str, tp.Dict[str, tp.Any]]:
    '''
    Тест на статзначимость различия ключевой метрики качества
    Параметры:
        sampler: Объект класса Sampler
        scorer: Объект класса Scorer. Используется при exec_env='default'
        metric_agg: Название агрегации метрики.
        data_type: Тип данных, на которых производится расчет метрики. Указывается имя атрибута семплера.
        main_column: Название колонки, содержащей ключевую метрику качества; если None, то усредняются все колонки в y
        value_threshold: Пороговое значение ключевой метрики качества при использовании 1-выбор-ого крит-ия Стьюдента
        extra_samplers: Дополнительные объекты Sampler, используемые, если в тесте участвует более одной модели
        same_questions: True, если разные модели отвечали на одинаковые вопросы; False, если на разные
        semaphore_threshold: Границы светофора
        bootstrap: Признак использования бутстрэпа
        bootstrap_iterations: Число итераций бутстрэпа
        bootstrap_ci_type: Тип доверительного интервала ('percentile', 'basic', 'normal')
        alternative: Тип альтернативной гипотезы ('greater', 'less', 'two-sided')
        exec_env: Переменная исполняемого окружения ('default' или 'sberds') 
        random_state: Начальное значение генератора случайных чисел
        is_info: True, если тест информативный
        p_value: Опциональное значение p-value.
            Если не None, то подсчет статистики не производится, и на основе переданного аргумента выставляется светофор.
        calc_metric_fn: Пользовательская функция расчета метрики.
            Используется при metric_agg != 'single_mean' и scorer is None.
    Результат:
        Словарь в соответствии с концепцией llm_val
    '''
    extra_samplers_keys = [] if extra_samplers is None else list(extra_samplers.keys())
    original_metric_y = get_real_metric(sampler,
                                        data_type,
                                        exec_env,
                                        main_column)
    figure = None
    metric_fn = np.mean
    bootstrap_data = None
    precomputed = {}
    if bootstrap:
        if not main_column:
            raise ValueError('Для режима bootstrap необходимо явно указать параметр main_column.')

        y_data = get_data(sampler, data_type, 'y', exec_env)
        valid_mask = y_data[main_column].notna()
        bootstrap_data = y_data[valid_mask].reset_index(drop=True)
        
        if metric_agg == 'single_mean':
            strategy = 'rigorous'
            bootstrap_data = bootstrap_data[main_column].values
            metric_fn = np.mean
        else:
            strategy = 'empirical'
            if scorer is not None:
                metric_fn = partial(calc_metric_values,
                                    scorer=scorer,
                                    metric_agg=metric_agg,
                                    data_type=data_type)
            elif calc_metric_fn is not None:
                metric_fn = calc_metric_fn
            else:
                raise ValueError(
                    "Для режима bootstrap с metric_agg != 'single_mean' необходимо передать "
                    "либо scorer, либо пользовательскую функцию расчета метрики через параметр calc_metric_fn."
                )

        ci_low, ci_high = bootstrap_confidence_interval(bootstrap_data,
                                                        bootstrap_iterations,
                                                        ci_type=bootstrap_ci_type,
                                                        random_state=random_state,
                                                        metric_fn=metric_fn)
        ci_low_99, ci_high_99 = bootstrap_confidence_interval(bootstrap_data,
                                                              bootstrap_iterations,
                                                              ci=0.99,  
                                                              ci_type=bootstrap_ci_type,
                                                              random_state=random_state,
                                                              metric_fn=metric_fn)
        precomputed['ci_low'] = ci_low
        precomputed['ci_high'] = ci_high
        precomputed['ci_low_99'] = ci_low_99
        precomputed['ci_high_99'] = ci_high_99
        figure = bootstrap_plot(bootstrap_data,
                                bootstrap_iterations,
                                ci_low,
                                ci_high,
                                random_state,
                                metric_fn=metric_fn,
                                ci_low_99=ci_low_99,
                                ci_high_99=ci_high_99)
    if p_value is None:
        if bootstrap and extra_samplers is None:
            p_value = bootstrap_p_value(bootstrap_data,
                                        value_threshold,
                                        bootstrap_iterations,
                                        alternative,
                                        random_state,
                                        metric_fn=metric_fn,
                                        strategy=strategy)
        elif extra_samplers is None:
            p_value = ttest_1samp(original_metric_y, 
                                  value_threshold, 
                                  alternative=alternative).pvalue
        else:
            p_value = test_many_samples(original_metric_y,
                                        extra_samplers,
                                        same_questions,
                                        data_type,
                                        exec_env,
                                        main_column)
    precomputed['p_value'] = p_value  
    report = report_valtest_stat_significance(p_value=p_value,
                                              extra_samplers_keys=extra_samplers_keys,
                                              data_type=data_type,
                                              semaphore_threshold=semaphore_threshold,
                                              figure=figure,
                                              is_info=is_info)
    return {'report': report, 
            'precomputed': precomputed}
      
            
def test_many_samples(original_metric_y: pd.Series,
                      extra_samplers: tp.Dict[str, tp.Any],
                      same_questions: bool=False,
                      data_type: str='test',
                      exec_env: str='default',
                      main_column: tp.Optional[str]=None) -> float:
    '''
    Функция для подсчета критериев для более чем одной модели
    Параметры:
        original_metric_y: Массив с метрикой валидируемой модели в разрезе объектов
        extra_samplers: Семплеры сравниваемых моделей
        same_questions: True, если разные модели отвечали на одинаковые вопросы, False, если на разные
        data_type: Тип данных, на которых производится расчет метрики. Указывается имя атрибута семплера.
        exec_env: Переменная исполняемого окружения ('default' или 'sberds') 
        main_column: Название колонки, содержащей ключевую метрику качества; если None, то усредняются все колонки в y
    Результат:
        p_value критериев для более чем одной модели
    '''
    if same_questions:
        p_value = test_many_samples_same_questions(original_metric_y,
                                                   extra_samplers,
                                                   data_type,
                                                   exec_env,
                                                   main_column)
    else:
        comparable_answers = get_real_metric(list(extra_samplers.values())[0],
                                             data_type,
                                             exec_env,
                                             main_column)
        p_value = ttest_ind(original_metric_y,
                            comparable_answers,
                            equal_var=False).pvalue
    return p_value
        
        
def test_many_samples_same_questions(original_metric_y: pd.Series,
                                     extra_samplers: tp.Dict[str, tp.Any],
                                     data_type: str='test',
                                     exec_env: str='default',
                                     main_column: tp.Optional[str]=None) -> float:
    '''
    Функция для подсчета критериев для более чем одной модели для случая с ответами на одни вопросы
    Параметры:
        original_metric_y: Массив с метрикой валидируемой модели в разрезе объектов
        extra_samplers: Семплеры сравниваемых моделей
        data_type: Тип данных, на которых производится расчет метрики. Указывается имя атрибута семплера.
        exec_env: Переменная исполняемого окружения ('default' или 'sberds') 
        main_column: Название колонки, содержащей ключевую метрику качества; если None, то усредняются все колонки в y
    Результат:
        p_value критериев для более чем одной модели для случая с ответами на одни вопросы
    '''
    if len(extra_samplers) == 1:
        p_value = calculate_wilcoxon(original_metric_y,
                                     extra_samplers,
                                     data_type,
                                     exec_env,
                                     main_column)
    else:
        p_value = calculate_friedman(original_metric_y,
                                     extra_samplers,
                                     data_type,
                                     exec_env,
                                     main_column)
    return p_value


def calculate_wilcoxon(original_metric_y: pd.Series,
                       extra_samplers: tp.Dict[str, tp.Any],
                       data_type: str='test',
                       exec_env: str='default',
                       main_column: tp.Optional[str]=None) -> float:
    '''
    Функция для подсчета критерия Уилкоксона
    Параметры:
        original_metric_y: Массив с метрикой валидируемой модели в разрезе объектов
        extra_samplers: Sampler сравниваемой модели
        data_type: Тип данных, на которых производится расчет метрики. Указывается имя атрибута семплера.
        exec_env: Переменная исполняемого окружения ('default' или 'sberds') 
        main_column: Название колонки, содержащей ключевую метрику качества; если None, то усредняются все колонки в y
    Результат:
        p_value критерия Уилкоксона
    '''
    comparable_answers = get_real_metric(list(extra_samplers.values())[0],
                                         data_type,
                                         exec_env,
                                         main_column)
    diff_for_test = original_metric_y - comparable_answers  
    p_value = wilcoxon(diff_for_test).pvalue
    return p_value


def calculate_friedman(original_metric_y: pd.Series, 
                       extra_samplers: tp.Dict[str, tp.Any],
                       data_type: str='test',
                       exec_env: str='default',
                       main_column: tp.Optional[str]=None) -> float:
    '''
    Функция для подсчета критерия Фридмана
    Параметры:
        original_metric_y: Массив с метрикой валидируемой модели в разрезе объектов
        extra_samplers: Семплеры сравниваемых моделей
        data_type: Тип данных, на которых производится расчет метрики. Указывается имя атрибута семплера.
        exec_env: Переменная исполняемого окружения ('default' или 'sberds') 
        main_column: Название колонки, содержащей ключевую метрику качества; если None, то усредняются все колонки в y
    Результат:
        p_value критерия Фридмана
    '''
    is_corrects = [original_metric_y]
    for sampler in extra_samplers.values():
        comparable_answers = get_real_metric(sampler,
                                             data_type,
                                             exec_env,
                                             main_column)
        is_corrects.append(comparable_answers)
    p_value = friedmanchisquare(*is_corrects).pvalue
    return p_value


def get_real_metric(sampler: tp.Union[Sampler, tp.Dict],
                    data_type: str='test',
                    exec_env: str='default',
                    main_column: tp.Optional[str]=None) -> pd.Series:
    '''
    Параметры:
        sampler: Sampler с данными, в которых хранится колонка с ключевой метрикой качества
        data_type: Тип данных, на которых производится расчет метрики. Указывается имя атрибута семплера.
        exec_env: Переменная исполняемого окружения ('default' или 'sberds') 
        main_column: Название колонки, содержащей ключевую метрику качества; если None, то усредняются все колонки в y
    Результат:
        Массив с метрикой валидируемой модели в разрезе объектов
    '''
    y_data = get_data(sampler,
                      data_type,
                      'y',
                      exec_env)
    if main_column:
        if main_column not in y_data.columns:
            raise ValueError(
                f"Колонка '{main_column}' не найдена в y_data. "
                f"Доступные колонки: {list(y_data.columns)}"
            )
        original_metric_y = y_data[main_column].dropna()
    else:
        y_data = y_data.dropna().reset_index(drop=True)
        original_metric_y = y_data.mean(axis=1)
        
    return original_metric_y


def calc_metric_values(y_df: pd.DataFrame,
                       scorer: Scorer,
                       metric_agg: str,
                       data_type: str='test') -> float:
    '''
    Рассчитывает метрику через scorer для переданного DataFrame.
    Параметры:
        y_df: DataFrame с данными для расчета метрики 
        scorer: Объект класса Scorer
        metric_agg: Название агрегации метрики (ключ из словаря scorer.metrics)
        data_type: Тип данных, на которых производится расчет метрики
    Результат:
        Скалярное значение рассчитанной метрики 
    '''
    class _MockSampler: pass
    mock_sampler = _MockSampler()
    setattr(mock_sampler,
            data_type,
            {'y': y_df})

    res = scorer.calc(sampler=mock_sampler, 
                      data_type=data_type, 
                      metric_name=metric_agg)
    return float(res[metric_agg])


def bootstrap_p_value(sample: tp.Union[pd.DataFrame, pd.Series, np.ndarray],
                      value_threshold: float,
                      iterations: int=1000,
                      alternative: str='greater',
                      random_state: tp.Optional[int]=None,
                      metric_fn: tp.Callable = None,
                      strategy: str='empirical') -> float:
    '''
    Параметры:
        sample: Массив наблюдений
        value_threshold: Проверяемый порог 
        iterations: Число итераций бутстрэпа
        alternative: Тип альтернативной гипотезы ('greater', 'less', 'two-sided')
        random_state: Начальное значение генератора случайных чисел
        metric_fn: Функция расчета метрики
        strategy: Стратегия бутстрапа ('rigorous' для теста с центровкой под H0).
    Результат:
        p-value одновыборочного критерия Стьюдента для бутстрапированной выборки
    '''
    rng = np.random.default_rng(random_state)
    observed = metric_fn(sample)
    if strategy == 'rigorous':
        data = np.asarray(sample) - observed + value_threshold
        boot_metrics = np.asarray([metric_fn(draw) for draw, _ in _bootstrap_samples(data, iterations, rng)])
        if alternative == 'greater':
            count = np.sum(boot_metrics >= observed)
        elif alternative == 'less':
            count = np.sum(boot_metrics <= observed)
        else:
            count = np.sum(np.abs(boot_metrics - value_threshold) >= np.abs(observed - value_threshold))
    else:
        boot_metrics = np.asarray([metric_fn(draw) for draw, _ in _bootstrap_samples(sample, iterations, rng)])
        if alternative == 'greater':
            count = np.sum(boot_metrics <= value_threshold)
        elif alternative == 'less':
            count = np.sum(boot_metrics >= value_threshold)
        else:
            count = np.sum(np.abs(boot_metrics - value_threshold) >= np.abs(observed - value_threshold))

    return float((count + 1) / (iterations + 1))


def bootstrap_confidence_interval(sample: tp.Union[pd.DataFrame, pd.Series, np.ndarray],
                                  iterations: int=1000,
                                  ci: float=0.95,
                                  ci_type: str='percentile',
                                  random_state: tp.Optional[int]=None,
                                  metric_fn: tp.Callable = None) -> tp.Tuple[float, float]:
    '''
    Параметры:
        sample: Массив наблюдений
        iterations: Число итераций бутстрэпа
        ci: Уровень доверительного интервала
        ci_type: Тип доверительного интервала ('percentile', 'basic', 'normal')
        random_state: Начальное значение генератора случайных чисел
        metric_fn: Функция расчета метрики
    Результат:
        Кортеж с границами доверительного интервала
    '''
    rng = np.random.default_rng(random_state)
    draws = np.asarray([metric_fn(draw) for draw, _ in _bootstrap_samples(sample, iterations, rng)])
    low, high = _bootstrap_interval(draws, metric_fn(sample), (1 - ci) / 2, ci_type, ddof=0)
    return float(low), float(high)


def bootstrap_plot(sample: tp.Union[pd.DataFrame, pd.Series, np.ndarray],
                   iterations: int=1000,
                   ci_low: float=None,
                   ci_high: float=None,
                   random_state: tp.Optional[int]=None,
                   metric_fn: tp.Callable = None,
                   ci_low_99: float=None,   
                   ci_high_99: float=None) -> plt.Figure:
    '''
    Параметры:
        sample: Массив наблюдений
        iterations: Число итераций бутстрэпа
        ci_low: Нижняя граница доверительного интервала
        ci_high: Верхняя граница доверительного интервала
        random_state: Начальное значение генератора случайных чисел для воспроизводимости
        metric_fn: Функция расчета метрики
        ci_low_99: Нижняя граница 99% доверительного интервала
        ci_high_99: Верхняя граница 99% доверительного интервала
    Результат:
        График с визуализацией доверительных интервалов
    '''   
    rng = np.random.default_rng(random_state)
    boot_metrics = [metric_fn(draw) for draw, _ in _bootstrap_samples(sample, iterations, rng)]
    fig, ax = plt.subplots()
    counts, bins, _ = ax.hist(boot_metrics, bins=30, color='blue', alpha=0.7)
    mu = np.mean(boot_metrics)
    sigma = max(np.std(boot_metrics), 1e-8)
    x = np.linspace(bins[0], bins[-1], 200)
    y = norm.pdf(x, mu, sigma)
    y_scaled = y * len(boot_metrics) * (bins[1] - bins[0])
    ax.plot(x,
            y_scaled,
            color='gray',
            label='normal distribution')
    if ci_low is not None and ci_high is not None:
        ax.axvline(ci_low,
                   color='red',
                   linestyle='--',
                   label='95% CI')
        ax.axvline(ci_high,
                   color='red',
                   linestyle='--')
    if ci_low_99 is not None and ci_high_99 is not None:
        ax.axvline(ci_low_99,
                   color='orange',
                   linestyle=':',
                   label='99% CI')
        ax.axvline(ci_high_99,
                   color='orange',
                   linestyle=':')
    ax.set_xlabel('Metric')
    ax.set_ylabel('Count bootstrap')
    ax.set_title('Bootstrap method')
    ax.legend()
    fig.tight_layout()
    return fig


def get_data(sampler_obj: tp.Union[Sampler, tp.Dict],
             data_type: str, 
             key: str, 
             exec_env: str='default') -> tp.Any:
    '''
    Параметры:
        sampler_obj: Объект сэмплера, содержащий данные для извлечения
        data_type: Тип данных, на которых производится расчет метрики. Указывается имя атрибута семплера.
        key: Ключ или имя атрибута для извлечения конкретных данных (например, 'X', 'y')
        exec_env: Переменная исполняемого окружения ('default' или 'sberds') 
    Результат:
        Содержимое sampler_obj из data_type по ключу key
    '''
    res = None
    if exec_env == 'default':
        res = getattr(sampler_obj, data_type)[key]
    elif exec_env == 'sberds':
        res = sampler_obj[data_type][key]
    return res
