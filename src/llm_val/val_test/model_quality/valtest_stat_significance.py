import numpy as np
import typing as tp
import pandas as pd
from scipy.stats import norm
import matplotlib.pyplot as plt
from scipy.stats import friedmanchisquare, wilcoxon, ttest_1samp, ttest_ind
from dataclasses import replace
from functools import partial
from pickle import PicklingError
from types import SimpleNamespace
from joblib import hash as joblib_hash
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from llm_val.sampler.Sampler import Sampler
from llm_val.scorer.BinaryClassScorer import BinaryClassScorer
from llm_val.scorer.NerScorer import NerScorer
from llm_val.scorer.Scorer import Scorer
from llm_val.scorer.UniversalScorer import UniversalScorer
from llm_val.utils.metrics import METRICS
from llm_val.utils.ner_metrics import NER_METRICS
from llm_val.utils.report_helper import semaphore_by_threshold
from llm_val.val_test.model_quality.stat_significance import (
    CACHE_VERSION,
    TERMS,
    VERSION,
    Hypothesis,
    NerMatching,
    report_significance,
    run_significance,
)
from llm_val.val_test.model_quality.stat_significance import metric_kind as normalize_metric_kind


_BINARY_SCORERS = {'accuracy': accuracy_score, 'precision': precision_score, 'recall': recall_score, 'f1': f1_score}
_NER_MICRO_F1 = {'ner_exact_match_micro_f1', 'ner_partial_match_micro_f1'}


def report_valtest_stat_significance(p_value: float,
                                     extra_samplers_keys: tp.List=[],
                                     data_type: str='test',
                                     semaphore_threshold: tp.Tuple[float, float]=(0.01, 0.05),
                                     figure: plt.Figure=None,
                                     is_info: bool=False) -> tp.Dict[str, tp.Any]:
    '''
    Формирует отчёт.
    Параметры:
        p_value: Значение p-value
        extra_samplers_keys: Названия сравниваемых моделей
        data_type: Тип данных, на которых производится расчет метрики. Указывается имя атрибута семплера.
        semaphore_threshold: Границы светофора. Указываются в порядке возрастания
        figure: График с визуализацией доверительных интервалов
        is_info: True, если тест информативный
    Результат:
        Отчёт в формате llm_val.
    '''
    samplers_str = '' if not extra_samplers_keys else ' ' + ', '.join(extra_samplers_keys)
    color = 'gray' if is_info else semaphore_by_threshold(value=p_value,
                                                          threshold=semaphore_threshold,
                                                          greater_is_better=False,
                                                          left_border_is_bigger=True,
                                                          right_border_is_bigger=False)
    res_table = pd.DataFrame({f'Значение p-value на {data_type}{samplers_str}': [p_value],
                              'Результат теста': [color]})
    fig_list = [figure] if figure is not None else []
    res_dict = {}
    res_dict['semaphore'] = color
    res_dict['result_plots'] = fig_list
    res_dict['result_dataframes'] = [res_table]
    return res_dict


def valtest_stat_significance(sampler: tp.Optional[tp.Union[Sampler, tp.Dict]],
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
                              methodology_version: tp.Optional[str] = None,
                              cache_version: tp.Optional[int] = None,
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
    if methodology_version == VERSION and comparisons:
        if sampler is None and significance_level not in (None, cached_significance_level):
            raise ValueError('Для изменения уровня значимости передайте sampler.')
        if sampler is None or (cache_version == CACHE_VERSION and 'input_signature' in parameters
                               and cached_parameters == parameters
                               and significance_level == cached_significance_level):
            archived = cache_version != CACHE_VERSION
            info_mode = archived if is_info is None else is_info
            decision = cached_bootstrap_decision or {}
            if (bootstrap_justification is None and not info_mode and not archived
                    and tuple(decision.get('threshold', ())) == tuple(semaphore_threshold)):
                bootstrap_justification = decision.get('justification')
            result = report_significance(
                comparisons, is_info=info_mode, semaphore_threshold=semaphore_threshold,
                significance_level=cached_significance_level, cache_version=cache_version,
                bootstrap_justification=bootstrap_justification,
            )
            result['precomputed']['cached_parameters'] = cached_parameters
            if decision and not archived:
                result['precomputed'].setdefault('cached_bootstrap_decision', decision)
            return result
    if sampler is None:
        if methodology_version is not None or p_value is None or bootstrap_justification is not None:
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
    primary = Hypothesis(metric_agg, kind, float(reference), metric, bool(baselines), main_column)
    hypotheses = [primary, *_additional_hypotheses(primary, metric_name, metric_thresholds, accuracy_column)]
    result = run_significance(
        frames, baselines, hypotheses,
        paired=same_questions, id_column=id_column, positive_label=positive_label, ner=ner,
        alternative=alternative, methods=methods, iterations=bootstrap_iterations,
        ci_type=bootstrap_ci_type, random_state=random_state, significance_level=significance_level,
        is_info=bool(is_info), semaphore_threshold=semaphore_threshold,
        bootstrap_justification=bootstrap_justification,
    )
    result['precomputed']['cached_parameters'] = parameters
    return result


def _additional_hypotheses(primary, metric_name, metric_thresholds, accuracy_column):
    for name, threshold in (metric_thresholds or {}).items():
        additional_kind = _metric_alias(name)
        if _is_primary_metric(additional_kind, primary.kind, metric_name):
            yield replace(primary, label=name, reference=float(threshold), compare_versions=False)
            continue
        if additional_kind not in TERMS:
            raise ValueError(f'Неизвестная метрика классификации в metric_thresholds: {name!r}.')
        column = accuracy_column if additional_kind == 'accuracy' else None
        yield Hypothesis(name, additional_kind, float(threshold), None, False, column)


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
    return (implementation is BinaryClassScorer.calc and call is _BINARY_SCORERS[kind]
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
    return NerMatching(entities, exact_match, ignore_repetitions)


def _score_significance_metric(rows, scorer, metric_agg, data_type, main_column, main_metric, ner, is_ner_micro_f1):
    sample = SimpleNamespace(**{data_type: {'y': rows}}, entity_types=ner.entity_types)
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


def valtest_stat_significance_legacy(sampler: tp.Union[Sampler, tp.Dict],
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
    n = len(sample)
    observed = metric_fn(sample)
    if strategy == 'rigorous':
        data = np.asarray(sample)
        centered_data = data - observed + value_threshold
        boot_metrics = np.empty(iterations)
        for i in range(iterations):
            boot_metrics[i] = metric_fn(rng.choice(centered_data, size=n, replace=True))
            
        if alternative == 'greater':
            count = np.sum(boot_metrics >= observed)
        elif alternative == 'less':
            count = np.sum(boot_metrics <= observed)
        else:
            count = np.sum(np.abs(boot_metrics - value_threshold) >= np.abs(observed - value_threshold))
    else:
        idx = np.arange(n)
        boot_metrics = np.empty(iterations)
        for i in range(iterations):
            if isinstance(sample, (pd.DataFrame, pd.Series)):
                boot_sample = sample.iloc[rng.choice(idx, size=n, replace=True)]
            else:
                boot_sample = sample[rng.choice(idx, size=n, replace=True)]
            boot_metrics[i] = metric_fn(boot_sample)
    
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
    boot_metrics = []
    n = len(sample)
    idx = np.arange(n)
    
    if isinstance(sample, (pd.DataFrame, pd.Series)):
        for _ in range(iterations):
            boot_metrics.append(metric_fn(sample.iloc[rng.choice(idx, size=n, replace=True)]))
    else:
        for _ in range(iterations):
            boot_metrics.append(metric_fn(sample[rng.choice(idx, size=n, replace=True)]))
            
    boot_metrics = np.array(boot_metrics)
    alpha = (1 - ci) / 2
    theta_hat = metric_fn(sample)
    
    if ci_type == 'percentile':
        lower = np.quantile(boot_metrics, alpha)
        upper = np.quantile(boot_metrics, 1 - alpha)
    elif ci_type == 'basic':
        lower = 2 * theta_hat - np.quantile(boot_metrics, 1 - alpha)
        upper = 2 * theta_hat - np.quantile(boot_metrics, alpha)
    elif ci_type == 'normal':
        std = np.std(boot_metrics)
        z = norm.ppf(1 - alpha)
        lower = theta_hat - z * std
        upper = theta_hat + z * std
    return (float(lower), float(upper))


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
    n = len(sample)
    idx = np.arange(n)
    boot_metrics = []
    if isinstance(sample, (pd.DataFrame, pd.Series)):
        for _ in range(iterations):
            boot_metrics.append(metric_fn(sample.iloc[rng.choice(idx, size=n, replace=True)]))
    else:
        for _ in range(iterations):
            boot_metrics.append(metric_fn(sample[rng.choice(idx, size=n, replace=True)]))         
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
