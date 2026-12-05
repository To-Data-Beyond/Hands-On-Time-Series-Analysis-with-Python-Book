"""Chapter 11 exercise: send untraced numbers back to the agent, at most twice."""
import json
import re

import anthropic
import holidays
import pandas as pd
from dotenv import find_dotenv, load_dotenv

# The data and the tools of the chapter (without the chart and the models)
load = pd.read_csv('../../data/fi_electricity_load.csv',
                   parse_dates=['timestamp_utc'], index_col='timestamp_utc')
load = load['load_mw'].resample('h').mean()
load.index = load.index.tz_localize(None)
temperature = pd.read_csv('../../data/finland_temperature_hourly.csv',
                          parse_dates=['timestamp_utc'],
                          index_col='timestamp_utc').mean(axis=1)
temperature.index = temperature.index.tz_localize(None)
FIRST_DAY, LAST_DAY = load.index[0].date(), load.index[-1].date()


def check_period(start, end):
    """Check the dates and return the hours from start to end, inclusive"""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start.date() < FIRST_DAY or end.date() > LAST_DAY:
        raise ValueError(f'No data outside {FIRST_DAY} to {LAST_DAY}')
    if end < start or (end - start).days > 62:
        raise ValueError('The period must be 1 to 63 days long')
    return slice(start, end + pd.Timedelta(hours=23))


def daily_load(start, end):
    days = load[check_period(start, end)].resample('D').mean()
    return {str(day.date()): round(value) for day, value in days.items()}


def daily_temperature(start, end):
    hours = temperature[check_period(start, end)]
    days = hours.resample('D').mean()
    return {str(day.date()): round(float(value), 1)
            for day, value in days.items()}


def finnish_holidays(start, end):
    hours = check_period(start, end)
    years = range(hours.start.year, hours.stop.year + 1)
    calendar = holidays.Finland(years=years, language='en_US')
    return {str(day): name for day, name in sorted(calendar.items())
            if hours.start.date() <= day <= hours.stop.date()}


def compare_periods(start_a, end_a, start_b, end_b):
    """Mean load and temperature of period a and period b, and the change"""
    result = {}
    for name, (start, end) in [('a', (start_a, end_a)),
                               ('b', (start_b, end_b))]:
        hours = check_period(start, end)
        result[f'mean_load_mw_{name}'] = round(load[hours].mean())
        result[f'mean_temperature_c_{name}'] = round(
            float(temperature[hours].mean()), 1)
    change = result['mean_load_mw_b'] - result['mean_load_mw_a']
    result['load_change_mw'] = change
    result['load_change_percent'] = round(
        100 * change / result['mean_load_mw_a'], 1)
    result['temperature_change_c'] = round(
        result['mean_temperature_c_b'] - result['mean_temperature_c_a'], 1)
    return result


def describe(name, description, inputs):
    date = {'type': 'string', 'description': 'A date, YYYY-MM-DD'}
    return {'name': name, 'description': description,
            'input_schema': {'type': 'object',
                             'properties': {i: date for i in inputs},
                             'required': inputs}}


PERIOD = ['start', 'end']
TOOLS = {
    'daily_load': (daily_load, describe(
        'daily_load', 'Daily mean electricity load of Finland in MW, from '
        'start to end (at most 63 days).', PERIOD)),
    'daily_temperature': (daily_temperature, describe(
        'daily_temperature', 'Daily mean temperature in Finland in degrees '
        'C (Helsinki, Tampere and Oulu), from start to end.', PERIOD)),
    'finnish_holidays': (finnish_holidays, describe(
        'finnish_holidays', 'Public holidays in Finland from start to end.',
        PERIOD)),
    'compare_periods': (compare_periods, describe(
        'compare_periods', 'Mean load (MW) and mean temperature (C) of '
        'period a and period b, and the change from a to b in MW, percent '
        'and degrees C.', ['start_a', 'end_a', 'start_b', 'end_b'])),
}

NUMBER = re.compile(r'\d[\d,]*(?:\.\d+)?')


def untraced_numbers(answer, question, results):
    """Numbers of the answer that appear in no tool result"""
    sources = question + json.dumps(results)
    known = [float(n.replace(',', '')) for n in NUMBER.findall(sources)]
    flagged = []
    for number in NUMBER.findall(answer):
        value = float(number.replace(',', ''))
        decimals = len(number.split('.')[1]) if '.' in number else 0
        if not any(abs(round(k, decimals) - value) < 1e-9 for k in known):
            flagged.append(number)
    return flagged


load_dotenv(find_dotenv(usecwd=True))
client = anthropic.Anthropic()
MODEL = 'claude-haiku-5-5'


def run_checked_agent(question, system, tools, max_steps=10, max_fixes=2):
    """The agent loop of the chapter, plus the number check as a step:
    untraced numbers go back to the LLM, at most max_fixes times"""
    messages = [{'role': 'user', 'content': question}]
    schemas = [schema for function, schema in tools.values()]
    results, fixes = [], 0
    for step in range(1, max_steps + 1):
        response = client.messages.create(
            model=MODEL, max_tokens=2000, system=system, tools=schemas,
            messages=messages)
        messages.append({'role': 'assistant', 'content': response.content})
        if response.stop_reason != 'tool_use':
            answer = ''.join(block.text for block in response.content
                             if block.type == 'text')
            flagged = untraced_numbers(answer, question, results)
            print(f'--- Answer after step {step}:\n{answer}')
            print('Untraced numbers:', flagged)
            if not flagged or fixes == max_fixes:
                return answer, flagged
            # Send the untraced numbers back, as a new user message
            fixes += 1
            messages.append({'role': 'user', 'content': (
                "These numbers don't come from a tool result: "
                + ', '.join(flagged) + '. Use the tools to get them, or '
                'remove them.')})
            continue
        replies = []
        for block in response.content:
            if block.type != 'tool_use':
                continue
            print(f'Step {step}: {block.name}({block.input})')
            try:
                result, failed = tools[block.name][0](**block.input), False
            except Exception as error:
                result, failed = {'error': str(error)}, True
            results.append(result)
            replies.append({'type': 'tool_result', 'tool_use_id': block.id,
                            'content': json.dumps(result),
                            'is_error': failed})
        messages.append({'role': 'user', 'content': replies})
    return 'Stopped: too many steps.', None


loose_system = ('You are an analyst for the Finnish electricity grid. '
                'Answer with the tools. Keep the answer short.')
question = ('By how many percent was the mean load of 16-22 June 2025 lower '
            'than the week before? Was it warmer?')

# 1. The loose tools of the chapter: no compare_periods
print('=== Without compare_periods')
loose_tools = {name: tool for name, tool in TOOLS.items()
               if name != 'compare_periods'}
run_checked_agent(question, loose_system, loose_tools)

# 2. The same loose prompt, with compare_periods available
print('=== With compare_periods')
run_checked_agent(question, loose_system, TOOLS)
