"""Project settings for the pinned OpenHands SWE evaluator and its XML tools."""
import json
from pathlib import Path

from .task_checkout import prepare_episode_checkout


def agent_config_toml(cfg, model_name, base_url):
    """Materialize the same protocol for paired prediction and local rollout."""
    return '\n'.join([
        '[llm.cs6158]',
        'model = ' + json.dumps('openai/' + model_name),
        'base_url = ' + json.dumps(base_url),
        'api_key = "local-only"',
        'temperature = ' + str(float(cfg['temperature'])),
        'log_completions = true',
        'max_input_tokens = ' + str(cfg['max_context_tokens'] - cfg['max_new_tokens']),
        'max_output_tokens = ' + str(cfg['max_new_tokens']),
        'num_retries = ' + str(cfg['api_attempts']),
        'nonfncall_mode_add_in_context_learning_example = ' + json.dumps(cfg['nonfncall_mode_add_in_context_learning_example']),
        '',
        '[agent]',
        'use_microagents = ' + json.dumps(cfg['use_microagents']),
        '',
    ])


def configure_editor_arguments(converter):
    """Keep literal edit text across the pinned XML-to-tool conversion."""
    original = converter._extract_and_validate_params

    def validated_params(tool, matches, name):
        matches = list(matches)
        try:
            params = original(tool, matches, name)
        except converter.FunctionCallValidationError as exc:
            if name != 'str_replace_editor':
                raise
            raise converter.FunctionCallValidationError(
                f"{exc} Send a new call with separate <parameter=command> and "
                "<parameter=path> tags. For a read use command view; for an edit "
                "choose the command explicitly. The rejected call did not run."
            ) from exc
        if name == 'str_replace_editor':
            for match in matches:
                key, value = match.group(1, 2)
                if key in ('old_str', 'new_str', 'file_text'):
                    # convert_tool_call_to_string wraps multiline values in one
                    # LF at each end. Indentation and interior blank lines are data.
                    if value.startswith('\n') and value.endswith('\n') and len(value) >= 2:
                        value = value[1:-1]
                    params[key] = value
        return params

    converter._extract_and_validate_params = validated_params


def configure_evaluator(evaluator, *, use_microagents, output_dir):
    # The pinned get_config constructs a new AgentConfig per task and ignores
    # the [agent] section of the TOML passed to its CLI.
    original_config = evaluator.get_config
    original_instruction = evaluator.get_instruction
    original_initialize = evaluator.initialize_runtime

    def get_config(instance, metadata):
        config = original_config(instance, metadata)
        config.get_agent_config(metadata.agent_class).use_microagents = use_microagents
        return config

    def get_instruction(instance, metadata):
        instruction = original_instruction(instance, metadata)
        repo = '/workspace/' + evaluator._get_swebench_workspace_dir_name(instance)
        return (instruction + f'\nOnly changes inside the Git repository at {repo}/ are included in your patch.\n'
                'Inspect the checkout before editing. To list this repository, send this tool call:\n'
                '<function=str_replace_editor>\n<parameter=command>view</parameter>\n'
                f'<parameter=path>{repo}</parameter>\n</function>\n'
                'Use one tool call per turn. For each editor call include both command and absolute path. '
                'After editing, run a relevant test or reproduction in the checkout and inspect the output.\n')

    def initialize_runtime(runtime, instance):
        original_initialize(runtime, instance)
        record = Path(output_dir) / 'checkouts' / instance['instance_id'] / 'checkout.json'
        prepare_episode_checkout(runtime, instance['base_commit'], record)

    evaluator.get_config = get_config
    evaluator.get_instruction = get_instruction
    evaluator.initialize_runtime = initialize_runtime
