### Visualize First Example Data

Source: https://tinker-docs.thinkingmachines.ai/training-sampling

Visualizes the input, target, and weight for the first processed example, aiding in debugging.

```APIDOC
## Visualize First Example Data

### Description
Visualizes the input, target, and weight for the first processed example, aiding in debugging.

### Method
GET

### Endpoint
`/examples/first`

### Parameters
#### Query Parameters
- **tokenizer** (object) - Required - The tokenizer used for encoding/decoding.
- **processed_examples** (list) - Required - A list of processed examples.

### Request Example
```json
{
  "tokenizer": "<tokenizer_object>",
  "processed_examples": [
    {
      "model_input": {"to_ints": "() -> list"},
      "loss_fn_inputs": {"target_tokens": "tolist()", "weights": "tolist()"}
    }
  ]
}
```

### Response
#### Success Response (200)
- **visualization** (string) - A formatted string representing the visualized data.

#### Response Example
```json
{
  "visualization": "Input                Target               Weight\n--------------------------------------------------\n'English'            ':'                  0.0\n..."
}
```
```

--------------------------------

### Visualize First Example Data

Source: https://tinker-docs.thinkingmachines.ai/training-sampling

Prints a formatted table visualizing the input, target, and weight for each token in the first processed example. It decodes token IDs back into human-readable strings using a tokenizer. Dependencies include 'processed_examples' and a 'tokenizer'.

```python
datum0 = processed_examples[0]
print(f"{ 'Input':<20} {'Target':<20} {'Weight':<10}")
print("-" * 50)
for i, (inp, tgt, wgt) in enumerate(zip(datum0.model_input.to_ints(), datum0.loss_fn_inputs['target_tokens'].tolist(), datum0.loss_fn_inputs['weights'].tolist())):
    print(f"{repr(tokenizer.decode([inp])):<20} {repr(tokenizer.decode([tgt])):<20} {wgt:<10}")
```

--------------------------------

### Install Tinker Cookbook Locally

Source: https://tinker-docs.thinkingmachines.ai/install

Installs the Tinker Cookbook locally for browsing and editing code. This involves cloning the repository, navigating into the directory, and performing an editable install within a virtual environment.

```bash
git clone https://github.com/thinking-machines-lab/tinker-cookbook.git
cd tinker-cookbook
# Switch to your virtual environment
pip install -e .
```

--------------------------------

### Run Basic Supervised Learning Example

Source: https://tinker-docs.thinkingmachines.ai/supervised-learning/sl-basic

Command to execute the basic supervised learning recipe script, which fine-tunes a Llama-3.1-8B model on the NoRobots dataset. This requires Python and the Tinker library to be installed.

```bash
python -m tinker_cookbook.recipes.sl_basic
```

--------------------------------

### Install Tinker SDK and CLI

Source: https://tinker-docs.thinkingmachines.ai/install

Installs the Tinker SDK and CLI using pip. This makes the Python SDK for low-level operations and the tinker CLI for management functionality available.

```bash
pip install tinker
```

--------------------------------

### Prepare and Process Training Data for Tinker

Source: https://tinker-docs.thinkingmachines.ai/training-sampling

Defines a list of training examples for Pig Latin translation and processes them into the `tinker.types.Datum` format. This involves tokenizing inputs and outputs, assigning weights, and preparing sequences for the loss function using the client's tokenizer.

```python
# Define training examples for Pig Latin translation
examples = [
    {
        "input": "banana split",
        "output": "anana-bay plit-say"
    },
    {
        "input": "quantum physics",
        "output": "uantum-qay ysics-phay"
    },
    {
        "input": "donut shop",
        "output": "onut-day op-shay"
    },
    {
        "input": "pickle jar",
        "output": "ickle-pay ar-jay"
    },
    {
        "input": "space exploration",
        "output": "ace-spay exploration-way"
    },
    {
        "input": "rubber duck",
        "output": "ubber-ray uck-day"
    },
    {
        "input": "coding wizard",
        "output": "oding-cay izard-way"
    },
]

from tinker import types

# Get the tokenizer from the initialized training client
tokenizer = training_client.get_tokenizer()

# Function to process a single example into the required Datum format
def process_example(example: dict, tokenizer) -> types.Datum:
    prompt = f"English: {example['input']}\nPig Latin:"
    prompt_tokens = tokenizer.encode(prompt, add_special_tokens=True)
    prompt_weights = [0] * len(prompt_tokens)
    completion_tokens = tokenizer.encode(f" {example['output']}\n\n", add_special_tokens=False)
    completion_weights = [1] * len(completion_tokens)

    tokens = prompt_tokens + completion_tokens
    weights = prompt_weights + completion_weights

    input_tokens = tokens[:-1]
    target_tokens = tokens[1:] # Targets are shifted for next token prediction
    weights = weights[1:]

    # Create a Datum object for the training loss function
    return types.Datum(
        model_input=types.ModelInput.from_ints(tokens=input_tokens),
        loss_fn_inputs=dict(weights=weights, target_tokens=target_tokens)
    )

# Process all defined examples
processed_examples = [process_example(ex, tokenizer) for ex in examples]
```

--------------------------------

### Install Tinker and Tinker-Cookbook Packages (Bash)

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Commands to install the 'tinker' and 'tinker-cookbook' Python packages from their GitHub repositories using pip. This is the basic installation method.

```bash
pip install git+https://github.com/thinking-machines-lab/tinker.git
pip install git+https://github.com/thinking-machines-lab/tinker-cookbook.git
```

--------------------------------

### Create and Process Training Examples for Pig Latin Model

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Creates training examples for English to Pig Latin translation and processes them into the format required by the Tinker training client. The examples follow simple Pig Latin rules where words beginning with consonants have the initial consonant moved to the end with 'ay', while words beginning with vowels get 'way' appended. The code demonstrates tokenization, weight assignment for loss calculation, and data formatting for training.

```python
# Create some training examples
examples = [
    {
        "input": "banana split",
        "output": "anana-bay plit-say"
    },
    {
        "input": "quantum physics",
        "output": "uantum-qay ysics-phay"
    },
    {
        "input": "donut shop",
        "output": "onut-day op-shay"
    },
    {
        "input": "pickle jar",
        "output": "ickle-pay ar-jay"
    },
    {
        "input": "space exploration",
        "output": "ace-spay exploration-way"
    },
    {
        "input": "rubber duck",
        "output": "ubber-ray uck-day"
    },
    {
        "input": "coding wizard",
        "output": "oding-cay izard-way"
    },
]

# Convert examples into the format expected by the training client
from tinker import types

# Get the tokenizer from the training client
tokenizer = training_client.get_tokenizer()

def process_example(example: dict, tokenizer) -> types.Datum:
    # Format the input with Input/Output template
    # For most real use cases, you'll want to use a renderer / chat template,
    # (see later docs) but here, we'll keep it simple.
    prompt = f"English: {example['input']}\nPig Latin:"

    prompt_tokens = tokenizer.encode(prompt, add_special_tokens=True)
    prompt_weights = [0] * len(prompt_tokens)
    # Add a space before the output string, and finish with double newline
    completion_tokens = tokenizer.encode(f" {example['output']}\n\n", add_special_tokens=False)
    completion_weights = [1] * len(completion_tokens)

    tokens = prompt_tokens + completion_tokens
    weights = prompt_weights + completion_weights

    input_tokens = tokens[:-1]
    target_tokens = tokens[1:] # We're predicting the next token, so targets need to be shifted.
    weights = weights[1:]

    # A datum is a single training example for the loss function.
    # It has model_input, which is the input sequence that'll be passed into the LLM,
    # loss_fn_inputs, which is a dictionary of extra inputs used by the loss function.
    return types.Datum(
        model_input=types.ModelInput.from_ints(tokens=input_tokens),
        loss_fn_inputs=dict(weights=weights, target_tokens=target_tokens)
    )

processed_examples = [process_example(ex, tokenizer) for ex in examples]

# Visualize the first example for debugging purposes
datum0 = processed_examples[0]
print(f"{'Input':<20} {'Target':<20} {'Weight':<10}")
print("-" * 50)
for i, (inp, tgt, wgt) in enumerate(zip(datum0.model_input.to_ints(), datum0.loss_fn_inputs['target_tokens'].tolist(), datum0.loss_fn_inputs['weights'].tolist())):
    print(f"{repr(tokenizer.decode([inp])):<20} {repr(tokenizer.decode([tgt])):<20} {wgt:<10}")
```

--------------------------------

### Install Tinker-Cookbook with Optional Dependencies (Bash)

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Command to install 'tinker-cookbook' with optional 'envs' dependencies using a local editable install. This is useful if you need environment-related functionalities.

```bash
pip install -e ".[envs]"
```

--------------------------------

### Non-Editable Install of Tinker-Cookbook with Optional Dependencies (Bash)

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Command to install 'tinker-cookbook' with optional 'envs' dependencies using a non-editable install directly from the GitHub repository.

```bash
pip install "git+https://github.com/thinking-machines-lab/tinker-cookbook.git#egg=tinker-cookbook[envs]"
```

--------------------------------

### Prepare LoRA Training Data

Source: https://tinker-docs.thinkingmachines.ai/quickstart.py

This snippet prepares training data in the format required by the Tinker LoRA training client. It defines input-output examples, tokenizes them using a provided tokenizer, and formats them into 'Datum' objects. Dependencies include the 'tinker.types' module and a tokenizer obtained from the training client. The output is a list of processed training examples.

```python
# --- Code Block 3 ---
# Create some training examples
examples = [
    {
        "input": "banana split",
        "output": "anana-bay plit-say"
    },
    {
        "input": "quantum physics",
        "output": "uantum-qay ysics-phay"
    },
    {
        "input": "donut shop",
        "output": "onut-day op-shay"
    },
    {
        "input": "pickle jar",
        "output": "ickle-pay ar-jay"
    },
    {
        "input": "space exploration",
        "output": "ace-spay exploration-way"
    },
    {
        "input": "rubber duck",
        "output": "ubber-ray uck-day"
    },
    {
        "input": "coding wizard",
        "output": "oding-cay izard-way"
    },
]

# Convert examples into the format expected by the training client
from tinker import types

# Get the tokenizer from the training client
tokenizer = training_client.get_tokenizer()

def process_example(example: dict, tokenizer) -> types.Datum:
    # Format the input with Input/Output template
    # For most real use cases, you'll want to use a renderer / chat template,
    # (see later docs) but here, we'll keep it simple.
    prompt = f"English: {example['input']}\nPig Latin:"

    prompt_tokens = tokenizer.encode(prompt, add_special_tokens=True)
    prompt_weights = [0] * len(prompt_tokens)
    # Add a space before the output string, and finish with double newline
    completion_tokens = tokenizer.encode(f" {example['output']}\n\n", add_special_tokens=False)
    completion_weights = [1] * len(completion_tokens)

    tokens = prompt_tokens + completion_tokens
    weights = prompt_weights + completion_weights

    input_tokens = tokens[:-1]
    target_tokens = tokens[1:] # We're predicting the next token, so targets need to be shifted.
    weights = weights[1:]

    # A datum is a single training example for the loss function.
    # It has model_input, which is the input sequence that'll be passed into the LLM,
    # loss_fn_inputs, which is a dictionary of extra inputs used by the loss function.
    return types.Datum(
        model_input=types.ModelInput.from_ints(tokens=input_tokens),
        loss_fn_inputs=dict(weights=weights, target_tokens=target_tokens)
    )

processed_examples = [process_example(ex, tokenizer) for ex in examples]

# Visualize the first example for debugging purposes
datum0 = processed_examples[0]
print(f"{ 'Input':<20} {'Target':<20} {'Weight':<10}")
print("-" * 50)
for i, (inp, tgt, wgt) in enumerate(zip(datum0.model_input.to_ints(), datum0.loss_fn_inputs['target_tokens'].tolist(), datum0.loss_fn_inputs['weights'].tolist())):
    print(f"{ repr(tokenizer.decode([inp])):<20} { repr(tokenizer.decode([tgt])):<20} {wgt:<10}")
```

--------------------------------

### Local Editable Install of Tinker-Cookbook (Bash)

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Instructions for cloning the 'tinker-cookbook' repository and performing a local editable installation using pip. This is recommended for development and code modification.

```bash
git clone https://github.com/thinking-machines-lab/tinker-cookbook.git
cd tinker-cookbook
pip install -e .
```

--------------------------------

### Initialize Tinker Service and Training Client

Source: https://tinker-docs.thinkingmachines.ai/training-sampling

Sets up the Tinker API key and initializes a `ServiceClient` to discover available base models. It then creates a `TrainingClient` for a specified base model, essential for subsequent fine-tuning operations.

```python
import tinker

# Set your Tinker API key environment variable first:
# export TINKER_API_KEY=<your key>

# Initialize the ServiceClient to find available models
service_client = tinker.ServiceClient()
print("Available models:")
for item in service_client.get_server_capabilities().supported_models:
    print("- " + item.model_name)

# Specify the base model for fine-tuning
base_model = "Qwen/Qwen3-30B-A3B-Base" # Example base model

# Create the TrainingClient for the specified base model
training_client = service_client.create_lora_training_client(
    base_model=base_model
)
```

--------------------------------

### Sample from Model

Source: https://tinker-docs.thinkingmachines.ai/training-sampling

Samples from the trained model to generate text based on a prompt.

```APIDOC
## Sample from Model

### Description
Samples from the trained model to generate text based on a prompt.

### Method
POST

### Endpoint
`/sample`

### Parameters
#### Path Parameters
- **tokenizer** (object) - Required - The tokenizer used for encoding/decoding.

#### Request Body
- **training_client** (object) - Required - The client used to save weights and get the sampling client.
- **model_name** (string) - Required - The name to give the saved model weights.
- **prompt** (object) - Required - The input prompt for sampling (e.g., ModelInput.from_ints).
- **sampling_params** (object) - Required - Parameters for sampling (e.g., max_tokens, temperature, stop).
- **num_samples** (integer) - Optional - The number of samples to generate.

### Request Example
```json
{
  "training_client": "<training_client_object>",
  "model_name": "pig-latin-model",
  "prompt": {"from_ints": "([int_list])"},
  "sampling_params": {"max_tokens": 20, "temperature": 0.0, "stop": ["\n"]},
  "num_samples": 8
}
```

### Response
#### Success Response (200)
- **sequences** (list) - A list of generated sequences, each containing tokens.

#### Response Example
```json
{
  "sequences": [
    {"tokens": [int]},
    {"tokens": [int]}
  ]
}
```
```

--------------------------------

### Inference Example using Sampling Client (Python)

Source: https://tinker-docs.thinkingmachines.ai/api-reference/trainingclient

Demonstrates how to use a SamplingClient for model inference after saving weights. It shows creating the client, preparing an input prompt and sampling parameters, and then performing the sampling operation.

```python
# After training, create a sampling client directly
sampling_client = training_client.save_weights_and_get_sampling_client()

# Now use it for inference
prompt = types.ModelInput.from_ints(tokenizer.encode("Hello"))
params = types.SamplingParams(max_tokens=20)
result = sampling_client.sample(prompt, 1, params).result()
```

--------------------------------

### Compute Log Probabilities

Source: https://tinker-docs.thinkingmachines.ai/training-sampling

Computes the log probabilities for a given prompt using the sampling client.

```APIDOC
## Compute Log Probabilities

### Description
Computes the log probabilities for a given prompt using the sampling client.

### Method
POST

### Endpoint
`/compute_logprobs`

### Parameters
#### Path Parameters
- **tokenizer** (object) - Required - The tokenizer used for encoding/decoding.

#### Request Body
- **sampling_client** (object) - Required - The sampling client.
- **prompt** (object) - Required - The input prompt for which to compute log probabilities.
- **include_prompt_logprobs** (boolean) - Optional - Whether to include prompt log probabilities. Defaults to true.

### Request Example
```json
{
  "sampling_client": "<sampling_client_object>",
  "prompt": {"from_ints": "([int_list])"},
  "include_prompt_logprobs": true
}
```

### Response
#### Success Response (200)
- **prompt_logprobs** (list) - A list of log probabilities for each token in the prompt. The first element is None if `include_prompt_logprobs` is true.

#### Response Example
```json
{
  "prompt_logprobs": [null, -9.54505, -1.64629, -8.81116, ...]
}
```
```

--------------------------------

### Run DPO Training Script

Source: https://tinker-docs.thinkingmachines.ai/preferences/dpo-guide

Command-line interface for running Direct Preference Optimization (DPO) training. It requires specifying the log path, model name, dataset, renderer, learning rate, and DPO beta parameter. The script uses the `tinker_cookbook.recipes.preference.train` module.

```bash
python -m tinker_cookbook.recipes.preference.train \
    log_path=/tmp/dpo-hhh-experiment \
    model_name=meta-llama/Llama-3.2-1B \
    dataset=hhh \
    renderer_name=role_colon \
    learning_rate=1e-5 \
    dpo_beta=0.1
```

--------------------------------

### Compute Logprobs for a Sequence

Source: https://tinker-docs.thinkingmachines.ai/training-sampling

Computes the log probabilities for a given input prompt using the sampling client. This involves a prefill step and returns the log probabilities for each token in the prompt. Dependencies include 'sampling_client', 'types.ModelInput', and 'tinker.SamplingParams'.

```python
prompt = types.ModelInput.from_ints(tokenizer.encode("How many r's are in the word strawberry?"))
sample_response = sampling_client.sample(
    prompt=prompt,
    num_samples=1,
    sampling_params=tinker.SamplingParams(max_tokens=1),  # Must be at least 1 token, represents prefill step
    include_prompt_logprobs=True,
).result()

# example: [None, -9.54505, -1.64629, -8.81116, -3.50217, -8.25927, ...]
print(sample_response.prompt_logprobs)
```

```python
sampling_client.compute_logprobs(prompt).result()
```

--------------------------------

### Run Twenty Questions RL Training with Bash

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Executes the training script for the Twenty Questions reinforcement learning example. This command uses the uv package manager to launch the training module for a question-asking agent that learns to guess hidden words through multi-step interactions.

```bash
uv run python -m tinker_cookbook.recipes.twenty_questions.train
```

--------------------------------

### Save Weights and Get Sampling Client

Source: https://tinker-docs.thinkingmachines.ai/api-reference/trainingclient

Saves the current model weights and creates a synchronous SamplingClient for inference. This function is useful after training to immediately start inference.

```APIDOC
## Save Weights and Get Sampling Client

### Description
Saves the current model weights and creates a synchronous SamplingClient for inference. This function is useful after training to immediately start inference.

### Method
`save_weights_and_get_sampling_client`

### Parameters
#### Path Parameters
- **name** (str | None) - Optional - A name for the saved weights (currently ignored for ephemeral saves).
- **retry_config** (RetryConfig | None) - Optional - Configuration for retrying failed requests.

### Request Example
```python
# After training, create a sampling client directly
sampling_client = training_client.save_weights_and_get_sampling_client()

# Now use it for inference
prompt = types.ModelInput.from_ints(tokenizer.encode("Hello"))
params = types.SamplingParams(max_tokens=20)
result = sampling_client.sample(prompt, 1, params).result()
```

### Response
#### Success Response
- **SamplingClient** - A SamplingClient configured with the current model weights.
```

--------------------------------

### GET /training_runs

Source: https://tinker-docs.thinkingmachines.ai/api-reference/restclient

Lists available training runs with support for pagination.

```APIDOC
## GET /training_runs

### Description
List training runs with pagination support. This endpoint allows you to retrieve a list of training runs, with options to control the number of results and the starting offset.

### Method
GET

### Endpoint
`/training_runs`

### Parameters
#### Query Parameters
- **limit** (integer) - Optional - Maximum number of training runs to return (default 20).
- **offset** (integer) - Optional - Offset for pagination (default 0).

### Request Example
```python
# Assuming rest_client is initialized
future = rest_client.list_training_runs(limit=50)
response = future.result()
print(f"Found {len(response.training_runs)} training runs")
print(f"Total: {response.cursor.total_count}")
# Get next page
next_page = rest_client.list_training_runs(limit=50, offset=50)
```

### Response
#### Success Response (200)
- **training_runs** (array) - A list of training runs.
  - **training_run_id** (string) - The unique identifier for the training run.
  - **base_model** (string) - The base model used for the training run.
  - **is_lora** (boolean) - Indicates if the training run uses LoRA.
- **cursor** (object) - Pagination information.
  - **total_count** (integer) - The total number of training runs available.
  - **next_offset** (integer) - The offset for the next page of results.

#### Response Example
```json
{
  "training_runs": [
    {
      "training_run_id": "run-123",
      "base_model": "stable-diffusion-1.5",
      "is_lora": false
    }
  ],
  "cursor": {
    "total_count": 100,
    "next_offset": 50
  }
}
```
```

--------------------------------

### Compute Top-k Logprobs with Tinker Client

Source: https://tinker-docs.thinkingmachines.ai/training-sampling

This Python code demonstrates how to use the Tinker client to sample a response while including top-k log probabilities for each token. This is useful for understanding alternative token probabilities beyond the sampled token. It requires the 'tinker' library and a configured sampling client.

```python
import tinker

# Assuming sampling_client is already initialized and configured
# prompt = "Your input prompt here"

sample_response = sampling_client.sample(
    prompt=prompt,
    num_samples=1,
    sampling_params=tinker.SamplingParams(max_tokens=1),
    include_prompt_logprobs=True,
    topk_prompt_logprobs=5,
).result()

# The top-k prompt logprobs are accessible via:
sample_response.topk_prompt_logprobs

# Example of the output format for topk_prompt_logprobs:
# [
#  None,  # Logprobs for the prompt itself are not included in this format
#  [(14924, -1.17005), (755, -2.23255), (2, -2.73255), (791, -3.67005), (16309, -4.29505)], # Logprobs for the first token after the prompt
#  [(25, -1.64629), (3137, -2.39629), (11630, -2.89629), (21460, -3.83379), (14881, -4.02129)], # Logprobs for the second token
#  ...
# ]
```

--------------------------------

### Build Supervised Learning Examples with Token Weights (Python)

Source: https://tinker-docs.thinkingmachines.ai/rendering

This function prepares data for supervised learning by tokenizing messages and assigning per-token loss weights. It distinguishes between prompt tokens (weight 0) and completion tokens (weight 1), allowing the model to learn conversational continuation. Dependencies include the tinker_cookbook library.

```python
from tinker_cookbook.utils.format_colorized import format_colorized

tokens, weights = renderer.build_supervised_example(messages)
print(format_colorized(tokens, weights, tokenizer))
```

--------------------------------

### Get Training Run by ID in Python

Source: https://tinker-docs.thinkingmachines.ai/api-reference/restclient

Provides examples for retrieving training run information using its unique ID. It includes both synchronous and asynchronous methods. The synchronous method returns a `ConcurrentFuture`, while the asynchronous method directly returns the `TrainingRun` object.

```python
future = rest_client.get_training_run("run-id")
response = future.result()
print(f"Training Run ID: {response.training_run_id}, Base: {response.base_model}")
```

```python
response = await rest_client.get_training_run_async("run-id")
print(f"Training Run ID: {response.training_run_id}, Base: {response.base_model}")
```

--------------------------------

### Sample from Model for Translation

Source: https://tinker-docs.thinkingmachines.ai/training-sampling

Translates a given English phrase to Pig Latin by sampling from a trained model. It first obtains a sampling client, then defines the input prompt and sampling parameters (e.g., max tokens, temperature) for greedy sampling, and finally prints the decoded sequences. Dependencies include 'training_client', 'types.ModelInput', 'tokenizer', and 'types.SamplingParams'.

```python
# First, create a sampling client. We need to transfer weights
sampling_client = training_client.save_weights_and_get_sampling_client(name='pig-latin-model')

# Now, we can sample from the model.
prompt = types.ModelInput.from_ints(tokenizer.encode("English: coffee break\nPig Latin:"))
params = types.SamplingParams(max_tokens=20, temperature=0.0, stop=["\n"]) # Greedy sampling
future = sampling_client.sample(prompt=prompt, sampling_params=params, num_samples=8)
result = future.result()
print("Responses:")
for i, seq in enumerate(result.sequences):
    print(f"{i}: {repr(tokenizer.decode(seq.tokens))}")
```

--------------------------------

### Shortcut: Save Weights and Get Sampling Client

Source: https://tinker-docs.thinkingmachines.ai/save-load

A convenience method that saves weights for sampling and immediately returns a sampling client configured with those weights.

```APIDOC
## POST /save_weights_and_get_sampling_client

### Description
Saves model weights for sampling and returns a sampling client initialized with the saved weights.

### Method
POST

### Endpoint
`/save_weights_and_get_sampling_client`

### Parameters
#### Query Parameters
- **name** (string) - Required - A string to identify the checkpoint (e.g., "0000").

### Request Example
```json
{
  "name": "0000"
}
```

### Response
#### Success Response (200)
- **sampling_client** (object) - A client object configured for sampling with the newly saved weights.

#### Response Example
```json
{
  "sampling_client": { ... client object details ... }
}
```
```

--------------------------------

### GET /get_info

Source: https://tinker-docs.thinkingmachines.ai/api-reference/trainingclient

Retrieves information about the current model, including its configuration and metadata. This is a synchronous operation.

```APIDOC
## GET /get_info

### Description
Retrieves information about the current model, including its configuration and metadata. This is a synchronous operation.

### Method
GET

### Endpoint
/get_info

### Parameters
No parameters required.

### Response
#### Success Response (200)
- **response** (types.GetInfoResponse) - An object containing model configuration and metadata.

### Request Example
```python
info = training_client.get_info()
print(f"Model ID: {info.model_data.model_id}")
print(f"Base model: {info.model_data.model_name}")
print(f"LoRA rank: {info.model_data.lora_rank}")
```

### Response Example
```json
{
  "model_data": {
    "model_id": "model-abc-123",
    "model_name": "base-llama-7b",
    "lora_rank": 8
  }
}
```
```

--------------------------------

### Perform Training Update

Source: https://tinker-docs.thinkingmachines.ai/training-sampling

Performs a training update using the forward-backward pass and an optimizer step.

```APIDOC
## Perform Training Update

### Description
Performs a training update using the forward-backward pass and an optimizer step.

### Method
POST

### Endpoint
`/train/update`

### Parameters
#### Path Parameters
- **processed_examples** (list) - Required - The batch of data to train on.
- **loss_function** (string) - Required - The name of the loss function to use (e.g., 'cross_entropy').

#### Request Body
- **training_client** (object) - Required - The client for training operations.
- **optimizer_params** (object) - Required - Parameters for the optimizer (e.g., AdamParams with learning_rate).

### Request Example
```json
{
  "training_client": "<training_client_object>",
  "processed_examples": [
    {
      "model_input": {"to_ints": "() -> list"},
      "loss_fn_inputs": {"target_tokens": "tolist()", "weights": "tolist()"}
    }
  ],
  "loss_function": "cross_entropy",
  "optimizer_params": {"learning_rate": 1e-4}
}
```

### Response
#### Success Response (200)
- **loss_per_token** (float) - The computed weighted average log loss per token.

#### Response Example
```json
{
  "loss_per_token": 0.1234
}
```
```

--------------------------------

### GET /users/checkpoints

Source: https://tinker-docs.thinkingmachines.ai/api-reference/restclient

Lists all checkpoints across all user's training runs.

```APIDOC
## GET /users/checkpoints

### Description
List all checkpoints across all user's training runs. This endpoint provides a consolidated view of all checkpoints available to the authenticated user.

### Method
GET

### Endpoint
`/users/checkpoints`

### Parameters
*No specific parameters are documented for this endpoint in the provided text.* 

### Request Example
```python
# Assuming rest_client is initialized
user_checkpoints = rest_client.list_user_checkpoints().result()
# Process user_checkpoints list
```

### Response
#### Success Response (200)
*The structure of the response for `list_user_checkpoints` is not explicitly defined in the provided text, but it is expected to be a list of checkpoint objects similar to `list_checkpoints`.* 

#### Response Example
*Example response structure is based on inference from `list_checkpoints`.*
```json
{
  "checkpoints": [
    {
      "checkpoint_id": "checkpoint-user-abc",
      "checkpoint_type": "training",
      "training_run_id": "run-xyz"
    }
  ]
}
```
```

--------------------------------

### SessionStartEvent Object

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Telemetry event indicating the start of a session.

```APIDOC
## SessionStartEvent Object

### Description
Telemetry event for session start.

### Fields
- **event** (str) - Telemetry event type.
- **severity** (str) - Log severity level.
```

--------------------------------

### Train a Twenty Questions RL Agent

Source: https://tinker-docs.thinkingmachines.ai/rl/rl-envs

This command initiates the training process for a Twenty Questions RL agent, as implemented in the tinker-cookbook.recipes.twenty_questions module. The example involves a multi-step environment where one agent asks questions and another agent (Llama-3.1-8B-Instruct) guesses a hidden word. Both the player and answerer models are based on Llama-3.1-8B-Instruct.

```bash
python -m tinker_cookbook.recipes.twenty_questions.train
```

--------------------------------

### Set TINKER_API_KEY Environment Variable

Source: https://tinker-docs.thinkingmachines.ai/install

Sets the TINKER_API_KEY environment variable to your newly generated Tinker API key. This is necessary for authentication when using the Tinker service.

```bash
# Example for Linux/macOS
export TINKER_API_KEY='your_api_key_here'

# Example for Windows Command Prompt
set TINKER_API_KEY=your_api_key_here

# Example for Windows PowerShell
$env:TINKER_API_KEY='your_api_key_here'
```

--------------------------------

### Perform Training Updates

Source: https://tinker-docs.thinkingmachines.ai/training-sampling

Performs multiple training updates on a batch of data using a training client. It executes forward-backward passes and optimization steps, then calculates and prints the weighted average log loss per token. Dependencies include 'training_client', 'types.AdamParams', and 'numpy'.

```python
import numpy as np
for _ in range(6):
    fwdbwd_future = training_client.forward_backward(processed_examples, "cross_entropy")
    optim_future = training_client.optim_step(types.AdamParams(learning_rate=1e-4))

    # Wait for the results
    fwdbwd_result = fwdbwd_future.result()
    optim_result = optim_future.result()

    # fwdbwd_result contains the logprobs of all the tokens we put in. Now we can compute the weighted
    # average log loss per token.
    logprobs = np.concatenate([output['logprobs'].tolist() for output in fwdbwd_result.loss_fn_outputs])
    weights = np.concatenate([example.loss_fn_inputs['weights'].tolist() for example in processed_examples])
    print(f"Loss per token: {-np.dot(logprobs, weights) / weights.sum():.4f}")
```

--------------------------------

### Evaluate DPO Models with Inspect Framework

Source: https://tinker-docs.thinkingmachines.ai/preferences/dpo-guide

Script to evaluate trained Direct Preference Optimization (DPO) models using the inspect evaluation framework. This requires setting the `MODEL_PATH` environment variable and specifying the model name, evaluation tasks, and renderer name. The evaluation is performed using `tinker_cookbook.eval.run_inspect_evals`.

```bash
MODEL_PATH=tinker://YOUR_MODEL_PATH_HERE
python -m tinker_cookbook.eval.run_inspect_evals \
    model_path=$MODEL_PATH \
    model_name=meta-llama/Llama-3.2-1B \
    tasks=inspect_evals/ifeval \
    renderer_name=role_colon
```

--------------------------------

### GET /checkpoints

Source: https://tinker-docs.thinkingmachines.ai/api-reference/restclient

Lists available model checkpoints for a given training run.

```APIDOC
## GET /checkpoints/{training_run_id}

### Description
List available model checkpoints for a given training run. This endpoint returns a list of all checkpoints, including both training and sampler types, associated with a specific training run.

### Method
GET

### Endpoint
`/checkpoints/{training_run_id}`

### Parameters
#### Path Parameters
- **training_run_id** (string) - Required - The ID of the training run for which to list checkpoints.

### Request Example
```python
# Assuming rest_client is initialized
checkpoints_response = rest_client.list_checkpoints("run-id").result()
print(f"Found {len(checkpoints_response.checkpoints)} checkpoints")
for checkpoint in checkpoints_response.checkpoints:
    print(f"  {checkpoint.checkpoint_type}: {checkpoint.checkpoint_id}")
```

### Response
#### Success Response (200)
- **checkpoints** (array) - A list of checkpoint objects.
  - **checkpoint_id** (string) - The unique identifier for the checkpoint.
  - **checkpoint_type** (string) - The type of the checkpoint (e.g., 'training', 'sampler').

#### Response Example
```json
{
  "checkpoints": [
    {
      "checkpoint_id": "checkpoint-001",
      "checkpoint_type": "training"
    },
    {
      "checkpoint_id": "sampler-001",
      "checkpoint_type": "sampler"
    }
  ]
}
```
```

--------------------------------

### Custom Loss Function Examples in Python

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Provides examples of defining custom loss functions for Tinker's forward_backward_custom method, such as logprob squared loss and variance loss. These functions compute losses on log probabilities from input data, returning a loss tensor and a metrics dictionary. Dependencies include PyTorch and the Datum type; inputs are data (list of Datum) and logprobs (list of torch.Tensor); outputs are a tuple of loss and metrics; limitations include requiring use with training_client and handling multiple sequences.

```python
def logprob_squared_loss(data: list[Datum], logprobs: list[torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
    loss = (logprobs ** 2).sum()
    return loss, {"logprob_squared_loss": loss.item()}
```

```python
loss, metrics = training_client.forward_backward_custom(data, logprob_squared_loss)
```

```python
def variance_loss(data: list[Datum], logprobs: list[torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
    flat_logprobs = torch.cat(logprobs)
    variance = torch.var(flat_logprobs)
    return variance, {"variance_loss": variance.item()}
```

--------------------------------

### Asynchronously Get Information About the Current Model

Source: https://tinker-docs.thinkingmachines.ai/api-reference/trainingclient

Provides an asynchronous way to get information about the current model. It returns a GetInfoResponse containing model configuration and metadata without blocking the execution thread. Useful for fetching model details in async environments.

```python
async def get_info_async() -> types.GetInfoResponse:
    """
    Async version of get_info.
    """
    pass
```

--------------------------------

### Track Session Start Event in Python

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Represents a telemetry event indicating the start of a session. It includes the event type and severity level.

```python
class SessionStartEvent(BaseModel):
    event: str
    severity: str
```

--------------------------------

### Shortcut to Save Weights and Get Sampling Client with Tinker

Source: https://tinker-docs.thinkingmachines.ai/save-load

A convenient shortcut to simultaneously save model weights for sampling and create a sampling client. This combines the saving and client creation steps into a single function call.

```python
sampling_client = training_client.save_weights_and_get_sampling_client(name="0000")
```

--------------------------------

### GET /weights_info/{tinker_path}

Source: https://tinker-docs.thinkingmachines.ai/api-reference/restclient

Retrieves checkpoint information from a Tinker path.

```APIDOC
## GET /weights_info/{tinker_path}

### Description
Get checkpoint information from a Tinker path. This endpoint fetches metadata about a specific checkpoint identified by its Tinker path.

### Method
GET

### Endpoint
`/weights_info/{tinker_path}`

### Parameters
#### Path Parameters
- **tinker_path** (string) - Required - The Tinker path to the checkpoint (e.g., "tinker://run-id/weights/checkpoint-001").

### Request Example
```python
# Assuming rest_client is initialized
future = rest_client.get_weights_info_by_tinker_path("tinker://run-id/weights/checkpoint-001")
response = future.result()  # or await future
print(f"Base Model: {response.base_model}, LoRA Rank: {response.lora_rank}")
```

### Response
#### Success Response (200)
- **base_model** (string) - The base model associated with the checkpoint.
- **lora_rank** (integer) - The LoRA rank if applicable, otherwise null or omitted.

#### Response Example
```json
{
  "base_model": "stable-diffusion-xl-base-1.0",
  "lora_rank": 8
}
```
```

--------------------------------

### Perform LoRA Training Steps

Source: https://tinker-docs.thinkingmachines.ai/quickstart.py

This code performs one training step, including forward/backward pass and an optimizer step. It requires processed training examples, a training client, and uses Adam optimization with a specified learning rate. The output printed is the calculated loss per token for the current step. Dependencies include 'numpy' and the training client.

```python
# --- Code Block 4 ---
import numpy as np
for _ in range(6):
    fwdbwd_future = training_client.forward_backward(processed_examples, "cross_entropy")
    optim_future = training_client.optim_step(types.AdamParams(learning_rate=1e-4))

    # Wait for the results
    fwdbwd_result = fwdbwd_future.result()
    optim_result = optim_future.result()

    # fwdbwd_result contains the logprobs of all the tokens we put in. Now we can compute the weighted
    # average log loss per token.
    logprobs = np.concatenate([output['logprobs'].tolist() for output in fwdbwd_result.loss_fn_outputs])
    weights = np.concatenate([example.loss_fn_inputs['weights'].tolist() for example in processed_examples])
    print(f"Loss per token: {-np.dot(logprobs, weights) / weights.sum():.4f}")
```

--------------------------------

### Save Weights and Get Sampling Client (Async)

Source: https://tinker-docs.thinkingmachines.ai/api-reference/trainingclient

Asynchronously saves the current model weights and creates a SamplingClient for inference. This is the asynchronous counterpart to `save_weights_and_get_sampling_client`.

```APIDOC
## Save Weights and Get Sampling Client (Async)

### Description
Asynchronously saves the current model weights and creates a SamplingClient for inference. This is the asynchronous counterpart to `save_weights_and_get_sampling_client`.

### Method
`save_weights_and_get_sampling_client_async`

### Parameters
#### Path Parameters
- **name** (str | None) - Optional - A name for the saved weights (currently ignored for ephemeral saves).
- **retry_config** (RetryConfig | None) - Optional - Configuration for retrying failed requests.

### Response
#### Success Response
- **SamplingClient** - An instance of the SamplingClient configured for asynchronous inference.
```

--------------------------------

### GET /get_info_async

Source: https://tinker-docs.thinkingmachines.ai/api-reference/trainingclient

Asynchronously retrieves information about the current model. This is an asynchronous operation.

```APIDOC
## GET /get_info_async

### Description
Asynchronously retrieves information about the current model. This is an asynchronous operation.

### Method
GET

### Endpoint
/get_info_async

### Parameters
No parameters required.

### Response
#### Success Response (200)
- **response** (APIFuture[types.GetInfoResponse]) - An APIFuture containing the model information.

### Request Example
```python
# Get model info asynchronously
try:
    info_future = await training_client.get_info_async()
    info = await info_future
    print(f"Async Model ID: {info.model_data.model_id}")
    print(f"Async Base model: {info.model_data.model_name}")
    print(f"Async LoRA rank: {info.model_data.lora_rank}")
except Exception as e:
    print(f"An error occurred during async get_info: {e}")
```

### Response Example
```json
{
  "message": "Async get_info initiated."
}
```
```

--------------------------------

### GET /tinker_path/{tinker_path}

Source: https://tinker-docs.thinkingmachines.ai/api-reference/restclient

Retrieves training run information using a Tinker path.

```APIDOC
## GET /tinker_path/{tinker_path}

### Description
Get training run information using a Tinker path. This endpoint allows you to fetch details about a training run by providing its unique Tinker path.

### Method
GET

### Endpoint
`/tinker_path/{tinker_path}`

### Parameters
#### Path Parameters
- **tinker_path** (string) - Required - The Tinker path to the checkpoint (e.g., "tinker://run-id/weights/checkpoint-001").

### Request Example
```python
# Assuming rest_client is initialized
future = rest_client.get_training_run_by_tinker_path("tinker://run-id/weights/checkpoint-001")
response = future.result()
print(f"Training Run ID: {response.training_run_id}, Base: {response.base_model}")
```

### Response
#### Success Response (200)
- **training_run_id** (string) - The unique identifier for the training run.
- **base_model** (string) - The base model used for the training run.
- **is_lora** (boolean) - Indicates if the training run uses LoRA.

#### Response Example
```json
{
  "training_run_id": "run-id",
  "base_model": "stable-diffusion-xl-base-1.0",
  "is_lora": true
}
```
```

--------------------------------

### Get Server Capabilities

Source: https://tinker-docs.thinkingmachines.ai/api-reference/serviceclient

Queries the server for its supported features, capabilities, and limits, including available models and maximum batch size.

```APIDOC
## Get Server Capabilities

### Description
Queries the server's supported features and capabilities, including available models, features, and limits.

### Method
`get_server_capabilities`

### Endpoint
N/A (Client-side method)

### Parameters
This method takes no parameters.

### Request Example
```python
capabilities = service_client.get_server_capabilities()
print(f"Supported models: {capabilities.supported_models}")
print(f"Max batch size: {capabilities.max_batch_size}")
```

### Response
#### Success Response (200)
- **GetServerCapabilitiesResponse** (object) - An object containing server capabilities.
  - **supported_models** (list[str]) - List of supported model names.
  - **max_batch_size** (int) - The maximum batch size supported by the server.

#### Response Example
```json
{
  "supported_models": ["Qwen/Qwen2.5-7B", "Meta-Llama-3-8B"],
  "max_batch_size": 32
}
```
```

```APIDOC
## Get Server Capabilities (Async)

### Description
Asynchronous version of `get_server_capabilities`. Queries the server's supported features and capabilities.

### Method
`get_server_capabilities_async`

### Endpoint
N/A (Client-side method)

### Parameters
This method takes no parameters.

### Request Example
```python
capabilities = await service_client.get_server_capabilities_async()
print(f"Supported models: {capabilities.supported_models}")
```

### Response
#### Success Response (200)
- **GetServerCapabilitiesResponse** (object) - An object containing server capabilities.
  - **supported_models** (list[str]) - List of supported model names.
  - **max_batch_size** (int) - The maximum batch size supported by the server.

#### Response Example
```json
{
  "supported_models": ["Qwen/Qwen2.5-7B", "Meta-Llama-3-8B"],
  "max_batch_size": 32
}
```
```

--------------------------------

### GET /get_tokenizer

Source: https://tinker-docs.thinkingmachines.ai/api-reference/trainingclient

Retrieves the tokenizer associated with the current model.

```APIDOC
## GET /get_tokenizer

### Description
Retrieves the tokenizer associated with the current model.

### Method
GET

### Endpoint
/get_tokenizer

### Parameters
No parameters required.

### Response
#### Success Response (200)
- **response** (PreTrainedTokenizer) - A tokenizer object compatible with the model.

### Request Example
```python
tokenizer = training_client.get_tokenizer()
tokens = tokenizer.encode("Hello world")
text = tokenizer.decode(tokens)
print(f"Decoded text: {text}")
```

### Response Example
```json
{
  "tokenizer_type": "transformers.GPT2Tokenizer"
}
```
```

--------------------------------

### Compute Log Probabilities for Prompt Tokens (Python)

Source: https://tinker-docs.thinkingmachines.ai/api-reference/samplingclient

This example demonstrates how to use the `compute_logprobs` method to calculate the log probabilities for each token in a given prompt. It takes a ModelInput and returns a Future containing a list of log probabilities, where None indicates uncomputable probabilities. This is useful for analyzing token likelihood.

```python
prompt = types.ModelInput.from_ints(tokenizer.encode("Hello world"))
future = sampling_client.compute_logprobs(prompt)
logprobs = future.result()
for i, logprob in enumerate(logprobs):
    if logprob is not None:
        print(f"Token {i}: logprob = {logprob:.4f}")
```

--------------------------------

### GET /checkpoints/{training_run_id}/{checkpoint_id}/archive

Source: https://tinker-docs.thinkingmachines.ai/api-reference/restclient

Retrieves a signed URL to download a checkpoint archive.

```APIDOC
## GET /checkpoints/{training_run_id}/{checkpoint_id}/archive

### Description
Get a signed URL to download a checkpoint archive. This endpoint provides a temporary, authenticated URL for downloading the checkpoint files.

### Method
GET

### Endpoint
`/checkpoints/{training_run_id}/{checkpoint_id}/archive`

### Parameters
#### Path Parameters
- **training_run_id** (string) - Required - The ID of the training run containing the checkpoint.
- **checkpoint_id** (string) - Required - The ID of the checkpoint whose archive URL is requested.

### Request Example
```python
# Assuming rest_client is initialized
archive_url_response = rest_client.get_checkpoint_archive_url("run-id", "checkpoint-id").result()
print(f"Download URL: {archive_url_response.url}")
```

### Response
#### Success Response (200)
- **url** (string) - The signed URL for downloading the checkpoint archive.

#### Response Example
```json
{
  "url": "https://example.com/signed/download/url/for/checkpoint.zip?expires=1234567890&signature=abcdef12345"
}
```
```

--------------------------------

### Define a Basic RL Environment Interface (`Env`)

Source: https://tinker-docs.thinkingmachines.ai/rl/rl-envs

The `Env` class serves as the fundamental interface for a stateful RL environment where a single agent interacts. To implement a custom environment, you must define the `initial_observation` method to return the starting state and `step` method to process agent actions and return the subsequent state and reward. This interface operates on tokens for compatibility with training code that requires token-level information and log probabilities.

```python
class Env:
    """
    Stateful environment that a single agent interacts with.
    Discard after running for one episode.
    """

    async def initial_observation(self) -> tuple[Observation, StopCondition]:
        raise NotImplementedError

    async def step(self, action: Action) -> StepResult:
        raise NotImplementedError
```

--------------------------------

### GET /training_runs/{training_run_id}

Source: https://tinker-docs.thinkingmachines.ai/api-reference/restclient

Retrieves information and metadata for a specific training run.

```APIDOC
## GET /training_runs/{training_run_id}

### Description
Get training run info. This endpoint retrieves detailed information about a specific training run, including its ID and associated metadata.

### Method
GET

### Endpoint
`/training_runs/{training_run_id}`

### Parameters
#### Path Parameters
- **training_run_id** (string) - Required - The training run ID to get information for.

### Request Example
```python
# Assuming rest_client is initialized
training_run = rest_client.get_training_run("run-id").result()
print(f"Training Run ID: {training_run.training_run_id}, Base: {training_run.base_model}")
```

### Response
#### Success Response (200)
- **training_run_id** (string) - The unique identifier for the training run.
- **base_model** (string) - The base model used for the training run.
- **is_lora** (boolean) - Indicates if the training run uses LoRA.

#### Response Example
```json
{
  "training_run_id": "run-id",
  "base_model": "stable-diffusion-xl-base-1.0",
  "is_lora": true
}
```
```

--------------------------------

### Sample from Trained LoRA Model

Source: https://tinker-docs.thinkingmachines.ai/quickstart.py

This snippet demonstrates how to get a sampling client from a trained LoRA model and then use it to generate text. It requires a trained LoRA client, a tokenizer, and defines sampling parameters like max tokens and temperature. The output is a list of generated responses based on the provided prompt.

```python
# --- Code Block 5 ---
# First, create a sampling client. We need to transfer weights
sampling_client = training_client.save_weights_and_get_sampling_client(name='pig-latin-model')

# Now, we can sample from the model.
prompt=types.ModelInput.from_ints(tokenizer.encode("English: coffee break\nPig Latin:"))
params = types.SamplingParams(max_tokens=20, temperature=0.0, stop=["\n"]) # Greedy sampling
future = sampling_client.sample(prompt=prompt, sampling_params=params, num_samples=8)
result = future.result()
print("Responses:")
for i, seq in enumerate(result.sequences):
    print(f"{i}: { repr(tokenizer.decode(seq.tokens))}")
```

--------------------------------

### Save Weights and Get Sampling Client Asynchronously (Python)

Source: https://tinker-docs.thinkingmachines.ai/api-reference/trainingclient

Provides an asynchronous version of `save_weights_and_get_sampling_client`. This function saves the current model weights and creates an asynchronous SamplingClient. It takes an optional name for the weights and retry configuration.

```python
async def save_weights_and_get_sampling_client_async(
        name: str | None = None,
        retry_config: RetryConfig | None = None) -> SamplingClient:
    # Implementation details omitted for brevity
```

--------------------------------

### Get Server Capabilities Async

Source: https://tinker-docs.thinkingmachines.ai/api-reference/serviceclient

An asynchronous version of the get_server_capabilities function. It allows querying server capabilities without blocking the execution thread.

```python
async def get_server_capabilities_async(
) -> types.GetServerCapabilitiesResponse:
    # Implementation details omitted for brevity
```

--------------------------------

### Save Weights and Get Sampling Client (Python)

Source: https://tinker-docs.thinkingmachines.ai/api-reference/trainingclient

Saves the current model weights and then creates a SamplingClient for inference. It accepts an optional name for the weights (currently ignored for ephemeral saves) and retry configuration. Returns a configured SamplingClient.

```python
def save_weights_and_get_sampling_client(
        name: str | None = None,
        retry_config: RetryConfig | None = None) -> SamplingClient:
    # Implementation details omitted for brevity
```

--------------------------------

### Get Training Run by Tinker Path in Python

Source: https://tinker-docs.thinkingmachines.ai/api-reference/restclient

Illustrates how to fetch training run details using a 'tinker path', which typically points to a specific checkpoint within a run. Both synchronous and asynchronous versions are shown. The synchronous method returns a `ConcurrentFuture`.

```python
future = rest_client.get_training_run_by_tinker_path("tinker://run-id/weights/checkpoint-001")
response = future.result()
print(f"Training Run ID: {response.training_run_id}, Base: {response.base_model}")
```

```python
response = await rest_client.get_training_run_by_tinker_path_async("tinker://run-id/weights/checkpoint-001")
print(f"Training Run ID: {response.training_run_id}, Base: {response.base_model}")
```

--------------------------------

### Get Server Capabilities

Source: https://tinker-docs.thinkingmachines.ai/api-reference/serviceclient

Retrieves the server's supported features, available models, and operational limits. This function returns a GetServerCapabilitiesResponse object.

```python
capabilities = service_client.get_server_capabilities()
print(f"Supported models: {capabilities.supported_models}")
print(f"Max batch size: {capabilities.max_batch_size}")
```

--------------------------------

### TensorData Conversion Methods - Framework Integration

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Provides conversion methods to transform TensorData instances to and from NumPy arrays and PyTorch tensors. Handles data flattening and reshaping automatically. Requires corresponding frameworks to be installed for target conversions.

```python
@classmethod
    def from_numpy(cls, array: npt.NDArray[Any]) -> "TensorData":
        return cls(
            data=array.flatten().tolist(),
            dtype=_convert_numpy_dtype_to_tensor(array.dtype),
            shape=list(array.shape),
        )

    @classmethod
    def from_torch(cls, tensor: "torch.Tensor") -> "TensorData":
        return cls(
            data=tensor.flatten().tolist(),
            dtype=_convert_torch_dtype_to_tensor(tensor.dtype),
            shape=list(tensor.shape),
        )

    def to_numpy(self) -> npt.NDArray[Any]:
        """Convert TensorData to numpy array."""
        numpy_dtype = _convert_tensor_dtype_to_numpy(self.dtype)
        arr = np.array(self.data, dtype=numpy_dtype)
        if self.shape is not None:
            arr = arr.reshape(self.shape)
        return arr

    def to_torch(self) -> "torch.Tensor":
        """Convert TensorData to torch tensor."""
        if not _HAVE_TORCH:
            raise ImportError("PyTorch is not installed. Cannot convert to torch tensor.")

        torch_dtype = _convert_tensor_dtype_to_torch(self.dtype)
        tensor = torch.tensor(self.data, dtype=torch_dtype)
        if self.shape is not None:
            tensor = tensor.reshape(self.shape)
        return tensor

    def tolist(self) -> List[Any]:
        return self.to_numpy().tolist()
```

--------------------------------

### Plot Training and Test Loss from Metrics

Source: https://tinker-docs.thinkingmachines.ai/supervised-learning/sl-basic

Python code snippet to load training metrics from a JSONL file and plot the training and test loss using pandas and matplotlib. This is useful for visualizing the performance of the supervised learning experiment. Ensure pandas and matplotlib are installed.

```python
import pandas
import matplotlib.pyplot as plt
df = pandas.read_json("/tmp/tinker-examples/sl_basic/metrics.jsonl", lines=True)
plt.plot(df['train_mean_nll'], label='train_loss')
plt.plot(df['test/nll'].dropna(), label='test_loss')
plt.legend()
plt.show()
```

--------------------------------

### Get Information About the Current Model

Source: https://tinker-docs.thinkingmachines.ai/api-reference/trainingclient

Retrieves information about the current model, including its configuration and metadata such as model ID, base model name, and LoRA rank. This function is synchronous and returns a GetInfoResponse object.

```python
def get_info() -> types.GetInfoResponse:
    """
    Get information about the current model.
    Returns:
      * `GetInfoResponse` with model configuration and metadata
    """
    pass
```

--------------------------------

### Run Basic RL Script

Source: https://tinker-docs.thinkingmachines.ai/rl/rl-basic

Execute a minimal Reinforcement Learning script using Python. This command initiates the fine-tuning process for a specified model on a given dataset.

```shell
python -m tinker_cookbook.recipes.rl_basic
```

--------------------------------

### Python EncodedTextChunk Class

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Represents a chunk of text encoded as a sequence of token IDs. It provides a 'length' property to easily get the number of tokens.

```python
class EncodedTextChunk(StrictBase):
    tokens: Sequence[int]
    """Array of token IDs"""

    type: Literal["encoded_text"] = "encoded_text"

    @property
    def length(self) -> int:
        return len(self.tokens)
```

--------------------------------

### Get Checkpoint Archive URL Asynchronously

Source: https://tinker-docs.thinkingmachines.ai/api-reference/restclient

Asynchronously retrieves a signed URL to download a specific checkpoint archive. Returns a CheckpointArchiveUrlResponse directly, containing the download URL and expiration time. This is the asynchronous counterpart to `get_checkpoint_archive_url`.

```python
async def get_checkpoint_archive_url_async(
        training_run_id: types.ModelID,
        checkpoint_id: str) -> types.CheckpointArchiveUrlResponse:
    """
    Async version of get_checkpoint_archive_url.
    """
    pass
```

--------------------------------

### Get Recommended Learning Rate for LLMs in Python

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Demonstrates how to retrieve the recommended learning rate for a specific model using the get_lr utility function. Implements a formula considering model hidden size and architecture type (Qwen or Llama) with a LoRA multiplier of 10 and base rate of 5e-5.

```python
from tinker_cookbook.hyperparam_utils import get_lr
model_name = "meta-llama/Llama-3.2-1B"
print(get_lr(model_name))
```

--------------------------------

### Get Default Learning Rate

Source: https://tinker-docs.thinkingmachines.ai/supervised-learning/sweep-case-study

Retrieves the default learning rate recommendation for a given model. This function is part of the hyperparameter utilities in the tinker cookbook.

```python
from tinker_cookbook.hyperparam_utils import get_lr
print(get_lr("meta-llama/Llama-3.1-8B"))
```

--------------------------------

### Get Tokenizer for the Current Model

Source: https://tinker-docs.thinkingmachines.ai/api-reference/trainingclient

Retrieves the tokenizer associated with the current model. The returned object is a PreTrainedTokenizer compatible with the model, allowing for encoding and decoding of text. This is a synchronous operation.

```python
def get_tokenizer() -> PreTrainedTokenizer:
    """
    Get the tokenizer for the current model.
    Returns:
      * `PreTrainedTokenizer` compatible with the model
    """
    pass
```

--------------------------------

### Get Recommended Learning Rate (Python)

Source: https://tinker-docs.thinkingmachines.ai/supervised-learning/sl-hyperparams

Calculates the recommended learning rate for a given model based on its architecture and fine-tuning method (LoRA or full-finetuning). It uses constants for base learning rate, LoRA multiplier, and model-specific exponents.

```python
from tinker_cookbook.hyperparam_utils import get_lr
model_name = "meta-llama/Llama-3.2-1B"
recommended_lr = get_lr(model_name)
print(f"Recommended LR: {recommended_lr}")
```

--------------------------------

### Get Checkpoint Info by Tinker Path in Python

Source: https://tinker-docs.thinkingmachines.ai/api-reference/restclient

Shows how to retrieve detailed information about a checkpoint using its 'tinker path'. This method returns an `APIFuture` which is awaitable. The response includes details like the base model and LoRA rank if applicable.

```python
future = rest_client.get_weights_info_by_tinker_path("tinker://run-id/weights/checkpoint-001")
response = future.result()  # or await future
print(f"Base Model: {response.base_model}, LoRA Rank: {response.lora_rank}")
```

--------------------------------

### Initialize ServiceClient and Create Clients

Source: https://tinker-docs.thinkingmachines.ai/api-reference/serviceclient

Demonstrates how to initialize the ServiceClient and create instances of TrainingClient, SamplingClient, and RestClient. Initialization of ServiceClient is typically near-instant, while creating training clients might take longer.

```python
client = ServiceClient()

# Near-instant
training_client = client.create_lora_training_client(base_model="Qwen/Qwen3-8B")

# Near-instant
sampling_client = client.create_sampling_client(base_model="Qwen/Qwen3-8B")

# Near-instant
rest_client = client.create_rest_client()
```

--------------------------------

### Get Checkpoint Archive URL from Tinker Path

Source: https://tinker-docs.thinkingmachines.ai/api-reference/restclient

Retrieves a signed URL to download a checkpoint archive using its tinker path. Returns a Future containing a CheckpointArchiveUrlResponse with the URL and its expiration time. Handles synchronous calls.

```python
def get_checkpoint_archive_url_from_tinker_path(
        tinker_path: str
) -> ConcurrentFuture[types.CheckpointArchiveUrlResponse]:
    """
    Get signed URL to download checkpoint archive.
    Args:
      * `tinker_path`: The tinker path to the checkpoint


    Returns:
      * A `Future` containing the `CheckpointArchiveUrlResponse` with signed URL and expiration
    """
    pass
```

--------------------------------

### Get Checkpoint Archive URL

Source: https://tinker-docs.thinkingmachines.ai/api-reference/restclient

Retrieves a signed URL to download a specific checkpoint archive for a given training run ID and checkpoint ID. Returns a Future containing a CheckpointArchiveUrlResponse with the URL and its expiration time. Handles synchronous calls.

```python
def get_checkpoint_archive_url(
    training_run_id: types.ModelID,
    checkpoint_id: str
) -> ConcurrentFuture[types.CheckpointArchiveUrlResponse]:
    """
    Get signed URL to download checkpoint archive.
    Args:
      * `training_run_id`: The training run ID to download weights for
      * `checkpoint_id`: The checkpoint ID to download


    Returns:
      * A `Future` containing the `CheckpointArchiveUrlResponse` with signed URL and expiration
    """
    pass

# Example:
# future = rest_client.get_checkpoint_archive_url("run-id", "checkpoint-123")
# response = future.result()
# print(f"Download URL: {response.url}")
# print(f"Expires at: {response.expires_at}")
```

--------------------------------

### Overlapping Async Requests for Performance

Source: https://tinker-docs.thinkingmachines.ai/async

Shows an example pattern for overlapping asynchronous requests, specifically `forward_backward_async` and `optim_step_async`. This pattern submits subsequent requests before the previous ones complete to maximize throughput, especially crucial for Tinker's discrete clock cycles.

```python
# Submit forward_backward
fwd_bwd_future = await client.forward_backward_async(batch, loss_fn)

# Submit optim_step immediately (don't wait for forward_backward to finish)
optim_future = await client.optim_step_async(adam_params)

# Now retrieve results
fwd_bwd_result = await fwd_bwd_future
optim_result = await optim_future
```

--------------------------------

### Create training client with Tinker ServiceClient

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Creates a ServiceClient and TrainingClient for interacting with Tinker's training capabilities. Requires setting TINKER_API_KEY environment variable. Lists available models before creating the training client.

```python
import tinker
service_client = tinker.ServiceClient()
print("Available models:")
for item in service_client.get_server_capabilities().supported_models:
    print("- " + item.model_name)
```

```python
base_model = "Qwen/Qwen3-30B-A3B-Base"
training_client = service_client.create_lora_training_client(
    base_model=base_model
)
```

--------------------------------

### List Training Runs with Pagination in Python

Source: https://tinker-docs.thinkingmachines.ai/api-reference/restclient

Demonstrates how to list available training runs with support for pagination using `limit` and `offset` parameters. It shows fetching an initial set of runs and how to retrieve the next page of results. The response includes the training runs and cursor information for pagination.

```python
future = rest_client.list_training_runs(limit=50)
response = future.result()
print(f"Found {len(response.training_runs)} training runs")
print(f"Total: {response.cursor.total_count}")
# Get next page
next_page = rest_client.list_training_runs(limit=50, offset=50)
```

```python
response = await rest_client.list_training_runs_async(limit=50)
print(f"Found {len(response.training_runs)} training runs")
print(f"Total: {response.cursor.total_count}")
```

--------------------------------

### Get Checkpoint Archive URL Asynchronously from Tinker Path

Source: https://tinker-docs.thinkingmachines.ai/api-reference/restclient

Asynchronously retrieves a signed URL to download a checkpoint archive using its tinker path. Returns a CheckpointArchiveUrlResponse directly, containing the download URL and expiration time. This is the asynchronous counterpart to `get_checkpoint_archive_url_from_tinker_path`.

```python
async def get_checkpoint_archive_url_from_tinker_path_async(
        tinker_path: str) -> types.CheckpointArchiveUrlResponse:
    """
    Async version of get_checkpoint_archive_url_from_tinker_path.
    """
    pass
```

--------------------------------

### Plot RL Training Rewards (Python)

Source: https://tinker-docs.thinkingmachines.ai/rl/rl-loops

Visualizes the training rewards from the RL loop's metrics file. This Python code uses pandas to read the JSONL metrics and matplotlib to plot the 'reward/total' curve, allowing users to analyze the learning progress. Ensure pandas and matplotlib are installed.

```python
import pandas
import matplotlib.pyplot as plt
 
metrics_path = "/tmp/tinker-examples/rl-loop/metrics.jsonl"
df = pandas.read_json(metrics_path, lines=True)
plt.plot(df["reward/total"], label="reward/total")
plt.legend()
plt.show()
```

--------------------------------

### Create and Use SamplingClient for Text Generation (Python)

Source: https://tinker-docs.thinkingmachines.ai/api-reference/samplingclient

Demonstrates how to create a SamplingClient using a service client and generate text completions. It involves specifying a base model, encoding the prompt, setting sampling parameters, and retrieving the generated text. Dependencies include the Tinker types and a tokenizer.

```python
sampling_client = service_client.create_sampling_client(base_model="Qwen/Qwen2.5-7B")
prompt = types.ModelInput.from_ints(tokenizer.encode("The weather today is"))
params = types.SamplingParams(max_tokens=20, temperature=0.7)
future = sampling_client.sample(prompt=prompt, sampling_params=params, num_samples=1)
result = future.result()
```

--------------------------------

### Create and Manipulate Model Input in Python

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Defines the structure for model input, which consists of a sequence of chunks. It provides methods to create ModelInput from integer tokens, convert it back to integers, get its length, create an empty instance, and append new chunks or integer tokens.

```python
class ModelInput(StrictBase):
    chunks: List[ModelInputChunk]

    @classmethod
    def from_ints(cls, tokens: List[int]) -> "ModelInput":
        ...

    def to_ints(self) -> List[int]:
        ...

    def length(self) -> int:
        ...

    @classmethod
    def empty(cls) -> "ModelInput":
        ...

    def append(self, chunk: ModelInputChunk) -> "ModelInput":
        ...

    def append_int(self, token: int) -> "ModelInput":
        ...
```

--------------------------------

### Run DPO Training CLI

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Demonstrates how to execute the DPO training script from the command line. It utilizes the train_dpo_cli.py script, which provides a CLI interface for DPO training, allowing configuration of various parameters like log path, model name, dataset, and learning rate.

```bash
python -m tinker_cookbook.preference.train_dpo_cli \
    log_path=/tmp/dpo-hhh-experiment \
    model_name=meta-llama/Llama-3.2-1B \
    dataset=hhh \
    renderer_name=role_colon \
    learning_rate=1e-5 \
    dpo_beta=0.1
```

--------------------------------

### Importance Sampling Policy Gradient Implementation

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Implements importance sampling objective for policy gradients when learner policy differs from sampling policy. Uses exp(new_logprobs - logprobs) * advantages to compute weighted loss. Suitable for bandit settings in RLHF and RLVR setups.

```python
(exp(new_logprobs - logprobs) * advantages).sum()
```

--------------------------------

### Get Sampler Information

Source: https://tinker-docs.thinkingmachines.ai/api-reference/restclient

Retrieves detailed information about a specific sampler using its sampler ID. The sampler ID is typically in the format 'session-id:sample:0'. Returns an APIFuture containing a GetSamplerResponse object with details like the base model and model path. Both synchronous and asynchronous versions are available.

```python
def get_sampler(sampler_id: str) -> APIFuture[types.GetSamplerResponse]

# Example Usage (Sync):
future = rest_client.get_sampler("session-id:sample:0")
response = future.result()
print(f"Base model: {response.base_model}")
print(f"Model path: {response.model_path}")
```

```python
async def get_sampler_async(sampler_id: str) -> types.GetSamplerResponse

# Example Usage (Async):
response = await rest_client.get_sampler("session-id:sample:0")
print(f"Base model: {response.base_model}")
```

--------------------------------

### Initialize and Use RestClient in Python

Source: https://tinker-docs.thinkingmachines.ai/api-reference/restclient

Demonstrates how to initialize the RestClient and use its key methods to retrieve training run information and list checkpoints. It shows fetching a training run by ID and then listing its associated checkpoints. Assumes `service_client` is already initialized.

```python
rest_client = service_client.create_rest_client()
training_run = rest_client.get_training_run("run-id").result()
print(f"Training Run: {training_run.training_run_id}, LoRA: {training_run.is_lora}")
checkpoints = rest_client.list_checkpoints("run-id").result()
print(f"Found {len(checkpoints.checkpoints)} checkpoints")
for checkpoint in checkpoints.checkpoints:
    print(f"  {checkpoint.checkpoint_type}: {checkpoint.checkpoint_id}")
```

--------------------------------

### Get Session Information

Source: https://tinker-docs.thinkingmachines.ai/api-reference/restclient

Retrieves detailed information about a specific session, including all associated training runs and sampler IDs. Requires a session ID as input. Returns a Future containing a GetSessionResponse object. This is useful for understanding the structure and components of a session.

```python
def get_session(session_id: str) -> ConcurrentFuture[types.GetSessionResponse]

# Example Usage:
future = rest_client.get_session("session-id")
response = future.result()
print(f"Training runs: {len(response.training_run_ids)}")
print(f"Samplers: {len(response.sampler_ids)}")
```

```python
async def get_session_async(session_id: str) -> types.GetSessionResponse
```

--------------------------------

### Process RL Trajectory Groups for Training in Python

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Processes collected trajectories to prepare training data by filtering, advantage computation, and tokenization. It optionally removes groups with uniform rewards (all successes or failures), computes per-trajectory advantages within groups, and converts trajectories into token-level training examples compatible with the Tinker framework.

```python
from typing import List
from tinker_cookbook.rl.types import TrajectoryGroup
from tinker_cookbook.rl.train import (
    _remove_constant_reward_groups, 
    compute_advantages, 
    assemble_training_data
)

def process_trajectory_groups(trajectory_groups_P: List[TrajectoryGroup]):
    # (Optionally) Remove groups with all successes or all failures
    filtered_trajectory_groups_P = (
        _remove_constant_reward_groups(trajectory_groups_P)
    )
    # Compute advantages for each trajectory in each group
    advantages_P = compute_advantages(filtered_trajectory_groups_P)
    # Convert trajectories to token-level training examples
    data_D, _metadata_D = assemble_training_data(filtered_trajectory_groups_P, advantages_P)
    return data_D, _metadata_D
```

--------------------------------

### Initialize and Use TrainingClient in Python

Source: https://tinker-docs.thinkingmachines.ai/api-reference/trainingclient

Demonstrates how to initialize a TrainingClient using a service client and perform essential training operations like forward/backward passes and optimizer steps. It also shows how to save the trained model.

```python
training_client = service_client.create_lora_training_client(base_model="Qwen/Qwen2.5-7B")
fwdbwd_future = training_client.forward_backward(training_data, "cross_entropy")
optim_future = training_client.optim_step(types.AdamParams(learning_rate=1e-4))
fwdbwd_result = fwdbwd_future.result()  # Wait for gradients
optim_result = optim_future.result()    # Wait for parameter update
sampling_client = training_client.save_weights_and_get_sampling_client("my-model")
```

--------------------------------

### ServiceClient Initialization

Source: https://tinker-docs.thinkingmachines.ai/api-reference/serviceclient

Initializes the ServiceClient, which is the main entry point for the Tinker API. Advanced options like API keys and connection settings can be passed via kwargs.

```APIDOC
## ServiceClient Initialization

### Description
Initializes the ServiceClient, the primary interface for interacting with the Tinker API. This client allows for querying server capabilities and creating specialized clients for various tasks.

### Method
`__init__`

### Endpoint
N/A (Client-side initialization)

### Parameters
#### Keyword Arguments
- **kwargs** (dict) - Optional - Advanced options passed to the underlying HTTP client, including API keys, headers, and connection settings.

### Request Example
```python
# Near instant
client = ServiceClient()
```

### Response
N/A (Client-side object instantiation)
```

--------------------------------

### Overlapping Forward/Backward and Optimizer Steps in Python

Source: https://tinker-docs.thinkingmachines.ai/under-the-hood

Demonstrates naive vs. efficient methods for submitting forward-backward and optimizer step requests in Tinker's LoRA training. The naive approach uses three clock cycles due to sequential awaiting, while the better implementation submits both requests together, completing within a single clock cycle. This requires the `ServiceClient` and asynchronous operations.

```python
# Naive implementation (uses 3 clock cycles):
# Submit forward_backward, gets queued for clock cycle N
fwd_bwd_future = await client.forward_backward_async(batch, loss_fn)

# Wait for it to complete, and for client to receive the result
# Due to communication latency, this happens a little after cycle N+1 started
fwd_bwd_result = await fwd_bwd_future

# Submit optim_step, gets queued for clock cycle N+2
optim_future = await client.optim_step_async(adam_params)

# Wait for it to complete, and for client to receive the result
# This happens a little after cycle N+2 finishes
optim_result = await optim_future

# Total: forward_backward on cycle N, optim_step on cycle N+2
# This takes 3 clock cycles (plus the time we waited before cycle N started)


# Better implementation (uses 1 clock cycle):
# Submit both requests immediately. They'll both be slotted into the same clock cycle N
fwd_bwd_future = await client.forward_backward_async(batch, loss_fn)
optim_future = await client.optim_step_async(adam_params)

# Now wait for results - both operations happen on cycle N
fwd_bwd_result = await fwd_bwd_future
optim_result = await optim_future

# Total: both operations on cycle N
# This takes 1 clock cycle
```

--------------------------------

### Explore Available Tinker Models

Source: https://tinker-docs.thinkingmachines.ai/quickstart.py

This code snippet demonstrates how to initialize a ServiceClient and retrieve a list of supported models from the Tinker service. It iterates through the supported models and prints their names. No external dependencies beyond the 'tinker' library are required.

```python
#!/usr/bin/env python3
"""
Auto-generated Python script from markdown code blocks
"""

# --- Code Block 1 ---
import tinker
service_client = tinker.ServiceClient()
print("Available models:")
for item in service_client.get_server_capabilities().supported_models:
    print("- " + item.model_name)
```

--------------------------------

### Build Generation Prompt with Qwen Tokenizer

Source: https://tinker-docs.thinkingmachines.ai/rendering

This snippet demonstrates how to build a generation prompt from a list of messages using the Qwen tokenizer and Renderer class. It takes a list of messages as input and outputs a ModelInput object representing the prompt, which can then be decoded into human-readable text.

```python
from tinker_cookbook import renderers, tokenizer_utils
tokenizer = tokenizer_utils.get_tokenizer('Qwen/Qwen3-30B-A3B')
renderer = renderers.get_renderer('qwen3', tokenizer)
prompt = renderer.build_generation_prompt(messages[:-1])
print(prompt)
print('-'*10)
print(tokenizer.decode(prompt.to_ints()))
```

--------------------------------

### Define Variance Loss Function (Python)

Source: https://tinker-docs.thinkingmachines.ai/llms

Implements a custom loss function in Python to compute the variance across multiple sequences of log probabilities. It concatenates the input log probability tensors and then calculates their variance, returning the variance and a metrics dictionary. This is an example of a loss function operating on multiple sequences.

```python
def variance_loss(data: list[Datum], logprobs: list[torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
    flat_logprobs = torch.cat(logprobs)
    variance = torch.var(flat_logprobs)
    return variance, {"variance_loss": variance.item()}
```

--------------------------------

### Running Learning Rate Sweep Experiments in Bash

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Launches multiple supervised learning experiments with different learning rates in separate terminal windows. Depends on Python and the tinker_cookbook module. Inputs include learning_rate and log_path parameters; outputs are experiment logs in specified directories. Limitation: Requires manual terminal management or tmux for automation.

```bash
python -m tinker_cookbook.recipes.sl_loop learning_rate=0.003 log_path=/tmp/sft-lr-sweep/lr-0.003
python -m tinker_cookbook.recipes.sl_loop learning_rate=0.001 log_path=/tmp/sft-lr-sweep/lr-0.001
python -m tinker_cookbook.recipes.sl_loop learning_rate=0.0003 log_path=/tmp/sft-lr-sweep/lr-0.0003
python -m tinker_cookbook.recipes.sl_loop learning_rate=0.0001 log_path=/tmp/sft-lr-sweep/lr-0.0001
python -m tinker_cookbook.recipes.sl_loop learning_rate=0.0003 log_path=/tmp/sft-lr-sweep/lr-0.00003
python -m tinker_cookbook.recipes.sl_loop learning_rate=0.0001 log_path=/tmp/sft-lr-sweep/lr-0.00001
```

--------------------------------

### Generate Text Completions with SamplingClient (Python)

Source: https://tinker-docs.thinkingmachines.ai/api-reference/samplingclient

This snippet shows the usage of the `sample` method of the SamplingClient to generate text completions. It takes a prompt, the number of samples, and sampling parameters, returning a Future that resolves to the generated text. The output can be decoded using a tokenizer.

```python
prompt = types.ModelInput.from_ints(tokenizer.encode("The weather today is"))
params = types.SamplingParams(max_tokens=20, temperature=0.7)
future = sampling_client.sample(prompt=prompt, sampling_params=params, num_samples=1)
result = future.result()
for sample in result.samples:
    print(tokenizer.decode(sample.tokens))
```

--------------------------------

### Pydantic Type Definitions for SL Training Components in Python

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Defines Pydantic models for Adam optimizer parameters, logprobs computation response, and model creation response. Depends on Pydantic BaseModel and StrictBase. Inputs: Configuration values; outputs: Validated type instances for API or config use. Limitation: Uses strict validation; optional fields not included in these examples.

```python
class AdamParams(StrictBase):
    learning_rate: float = 0.0001
    """Learning rate for the optimizer"""

    beta1: float = 0.9
    """Coefficient used for computing running averages of gradient"""

    beta2: float = 0.95
    """Coefficient used for computing running averages of gradient square"""

    eps: float = 1e-12
    """Term added to the denominator to improve numerical stability"""


class ComputeLogprobsResponse(BaseModel):
    logprobs: Sequence[Optional[float]]

    type: Literal["compute_logprobs"] = "compute_logprobs"


class CreateModelResponse(BaseModel):
    model_id: ModelID

    type: Literal["create_model"] = "create_model"
```

--------------------------------

### Sample and Parse Assistant Response with Tinker

Source: https://tinker-docs.thinkingmachines.ai/rendering

This snippet shows how to sample a response from a model using a generated prompt and then parse that response back into a message format. It utilizes Tinker's SamplingParams, ServiceClient, and the Renderer's get_stop_sequences and parse_response methods.

```python
import tinker
from tinker.types import SamplingParams
service_client = tinker.ServiceClient()
sampling_client = service_client.create_sampling_client(base_model='Qwen/Qwen3-30B-A3B')
stop_sequences = renderer.get_stop_sequences()
print(f"Stop sequences: {stop_sequences}")
sampling_params = SamplingParams(max_tokens=100, temperature=0.5, stop=stop_sequences)
output = sampling_client.sample(prompt, sampling_params=sampling_params, num_samples=1).result()
print(f"Sampled tokens: {output.sequences[0].tokens}")
sampled_message, parse_success = renderer.parse_response(output.sequences[0].tokens)
print(f"Sampled message: {sampled_message}")
print(f"Parse success: {parse_success}")
```

--------------------------------

### Create Dummy Training Data

Source: https://tinker-docs.thinkingmachines.ai/clock_cycles.py

Generates a minimal training datum for demonstration purposes. It requires numpy and tinker.types. The datum includes model input and loss function inputs.

```python
import tinker
from tinker import types
import numpy as np

def create_dummy_datum():
    """Create a minimal training datum for demonstration purposes."""
    n = 16000
    return types.Datum(
        model_input=types.ModelInput.from_ints(np.arange(n).tolist()),
        loss_fn_inputs=dict(
            weights=np.ones(16000, dtype=np.float32),
            target_tokens=np.arange(16000, dtype=np.int64),
        ),
    )
```

--------------------------------

### Create Sampling Client (Async)

Source: https://tinker-docs.thinkingmachines.ai/api-reference/trainingclient

Creates an asynchronous SamplingClient for inference using the specified model path. This is the asynchronous version of `create_sampling_client`.

```APIDOC
## Create Sampling Client (Async)

### Description
Asynchronously creates a SamplingClient for inference using the specified model path. This is the asynchronous version of `create_sampling_client`.

### Method
`create_sampling_client_async`

### Parameters
#### Path Parameters
- **model_path** (str) - Required - The path to the model to be loaded.
- **retry_config** (RetryConfig | None) - Optional - Configuration for retrying failed requests.

### Response
#### Success Response
- **SamplingClient** - An instance of the SamplingClient configured for asynchronous inference.
```

--------------------------------

### Initialize LoRA Training Client

Source: https://tinker-docs.thinkingmachines.ai/quickstart.py

This code initializes a LoRA training client using a specified base model. It requires a pre-initialized ServiceClient and the name of the base model. The output is a training client object ready for further operations.

```python
# --- Code Block 2 ---
base_model = "Qwen/Qwen3-30B-A3B-Base"
training_client = service_client.create_lora_training_client(
    base_model=base_model
)
```

--------------------------------

### Run RL using Reward Model (Bash)

Source: https://tinker-docs.thinkingmachines.ai/llms-full

This command executes Reinforcement Learning using a pre-trained reward model. It specifies the environment ('hhh'), log path, and parameters for batching, group size, maximum tokens, and learning rate. The process involves generating completions and performing pairwise comparisons.

```bash
python -m tinker_cookbook.rl.train_cli \
    env=hhh \
    log_path=/tmp/tinker-examples/hhh-rl \
    groups_per_batch=256 \
    group_size=4 \
    max_tokens=400 \
    learning_rate=2e-5
```

--------------------------------

### POST /create_sampling_client

Source: https://tinker-docs.thinkingmachines.ai/api-reference/trainingclient

Creates a SamplingClient instance from saved model weights.

```APIDOC
## POST /create_sampling_client

### Description
Creates a SamplingClient instance from saved model weights.

### Method
POST

### Endpoint
/create_sampling_client

### Parameters
#### Request Body
- **model_path** (str) - Required - Tinker path to saved weights (e.g., "tinker://run-id/weights/checkpoint-001").
- **retry_config** (RetryConfig | None) - Optional - Configuration for retrying failed requests.

### Response
#### Success Response (200)
- **response** (SamplingClient) - A SamplingClient configured with the specified weights.

### Request Example
```python
sampling_client = training_client.create_sampling_client(
    "tinker://run-id/weights/checkpoint-001"
)
# Now you can use the sampling_client for inference
```

### Response Example
```json
{
  "client_id": "sampler-xyz-789",
  "model_path": "tinker://run-id/weights/checkpoint-001"
}
```
```

--------------------------------

### POST /load_state_with_optimizer

Source: https://tinker-docs.thinkingmachines.ai/api-reference/trainingclient

Loads model weights and optimizer state from a checkpoint. This is a synchronous operation.

```APIDOC
## POST /load_state_with_optimizer

### Description
Loads model weights and optimizer state from a checkpoint. This is a synchronous operation.

### Method
POST

### Endpoint
/load_state_with_optimizer

### Parameters
#### Request Body
- **path** (str) - Required - Tinker path to saved weights (e.g., "tinker://run-id/weights/checkpoint-001").

### Response
#### Success Response (200)
- **response** (types.LoadWeightsResponse) - The load response.

### Request Example
```python
# Resume training with optimizer state
load_future = training_client.load_state_with_optimizer(
    "tinker://run-id/weights/checkpoint-001"
)
await load_future
# Continue training with restored optimizer momentum
```

### Response Example
```json
{
  "message": "Model and optimizer state loaded successfully."
}
```
```

--------------------------------

### Download Weights via Tinker CLI

Source: https://tinker-docs.thinkingmachines.ai/download-weights

This snippet shows the command to download checkpoint weights using the Tinker CLI. It utilizes the `tinker checkpoint download` command and requires specifying the path where the weights should be saved. For more options, refer to the help command.

```bash
tinker checkpoint download $TINKER_CHECKPOINT_PATH
```

--------------------------------

### Train Student Model with Distillation Data using Python

Source: https://tinker-docs.thinkingmachines.ai/supervised-learning/prompt-distillation

This script fine-tunes a student model using the distillation dataset created in the previous step. It loads the data and applies optimized training configurations for tasks like language classification.

```bash
python -m tinker_cookbook.recipes.prompt_distillation.train
```

--------------------------------

### Model Creation and Sampling Parameters

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

This section details the parameters used for creating and sampling models, including base models, model paths, and sampling session configurations.

```APIDOC
## Model Creation and Sampling Parameters

### Description
Parameters for configuring model creation and sampling requests.

### Parameters
#### Request Body Parameters for Model Creation/Sampling:

- **base_model** (string) - Optional - The name of the base model to sample from. If not provided, it's inferred from `model_path`. Required if sampling against a base model.
- **model_path** (string) - Optional - The tinker:// path to your model weights or LoRA weights. If not provided, samples against the base model.
- **sampling_session_id** (string) - Optional - A sampling session ID to use instead of `model_path` or `base_model`. If provided with `seq_id`, the model configuration is loaded from the sampling session, useful for multi-turn conversations.
- **seq_id** (integer) - Optional - Sequence ID within the sampling session. Required when `sampling_session_id` is provided. Used to generate deterministic request IDs for the sampling request.
- **prompt_logprobs** (boolean) - Optional - If set to `true`, computes and returns logprobs on the prompt tokens. Defaults to `false`.
- **topk_prompt_logprobs** (integer) - Optional - If set to a positive integer, returns the top-k logprobs for each prompt token.
```

--------------------------------

### Run Supervised Learning Loop with Custom Learning Rate

Source: https://tinker-docs.thinkingmachines.ai/supervised-learning/sweep-case-study

Launches the supervised learning training loop with a specified learning rate and log path. This command is used to run individual experiments for the hyperparameter sweep.

```bash
python -m tinker_cookbook.recipes.sl_loop learning_rate=0.003 log_path=/tmp/sft-lr-sweep/lr-0.003
python -m tinker_cookbook.recipes.sl_loop learning_rate=0.001 log_path=/tmp/sft-lr-sweep/lr-0.001
python -m tinker_cookbook.recipes.sl_loop learning_rate=0.0003 log_path=/tmp/sft-lr-sweep/lr-0.0003
python -m tinker_cookbook.recipes.sl_loop learning_rate=0.0001 log_path=/tmp/sft-lr-sweep/lr-0.0001
python -m tinker_cookbook.recipes.sl_loop learning_rate=0.00003 log_path=/tmp/sft-lr-sweep/lr-0.00003
python -m tinker_cookbook.recipes.sl_loop learning_rate=0.00001 log_path=/tmp/sft-lr-sweep/lr-0.00001
```

--------------------------------

### Create Training Client From State Async

Source: https://tinker-docs.thinkingmachines.ai/api-reference/serviceclient

Asynchronous version of create_training_client_from_state. Allows non-blocking loading of a TrainingClient from saved model weights.

```python
async def create_training_client_from_state_async(
        path: str,
        user_metadata: dict[str, str] | None = None) -> TrainingClient:
    # Implementation details omitted for brevity
```

--------------------------------

### TrainingRunsResponse Object

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Response containing a list of training runs and pagination cursor.

```APIDOC
## TrainingRunsResponse Object

### Description
List of training runs.

### Fields
- **training_runs** (list) - List of training runs.
- **cursor** (object) - Pagination cursor information.
```

--------------------------------

### Asynchronous LoRA Training Loop

Source: https://tinker-docs.thinkingmachines.ai/clock_cycles.py

This Python code snippet outlines the core asynchronous training loop for LoRA models. It demonstrates how to create a training client, submit forward-backward and optimizer steps concurrently, and manage pending futures to achieve pipelining. It also includes logic for extracting and printing performance metrics.

```python
training_client = await service_client.create_lora_training_client_async(
        base_model="meta-llama/Llama-3.2-1B"
    )

    num_steps = 5
    last_completion_time = None
    last_clock_cycle = None
    first_clock_cycle = None
    pending_futures = None
    start_time = time.time()

    for step in range(num_steps):
        submit_start = time.time()
        print(f"\n[Step {step}]")

        # Submit the next batch immediately (before waiting for previous results)
        print(f"[Step {step}] Submitting forward_backward...")
        fwdbwd_future = await training_client.forward_backward_async(
            [create_dummy_datum()],
            loss_fn="cross_entropy",
        )

        print(f"[Step {step}] Submitting optim_step...")
        optim_future = await training_client.optim_step_async(
            adam_params=types.AdamParams(learning_rate=1e-4)
        )

        # Now wait for the PREVIOUS batch to complete (if there is one)
        if pending_futures is not None:
            prev_step = step - 1
            print(f"[Step {step}] Waiting for step {prev_step} to complete...")
            prev_fwdbwd, prev_optim = pending_futures

            fwdbwd_result = await prev_fwdbwd
            optim_result = await prev_optim

            # Extract metrics (clock cycle is in fwdbwd_result.metrics)
            fwdbwd_metrics = fwdbwd_result.metrics
            current_clock_cycle = fwdbwd_metrics["clock_cycle:unique"]
            loss = fwdbwd_metrics["loss:sum"]

            if first_clock_cycle is None:
                first_clock_cycle = current_clock_cycle

            completion_time = time.time()
            prev_duration = completion_time - prev_submit_start

            print(f"[Step {step}] ✓ Step {prev_step} completed in {prev_duration:.2f}s")
            print(f"[Step {step}]   Loss: {loss:.4f}")
            print(f"[Step {step}]   Clock cycle: {current_clock_cycle}")

            # Calculate and display clock cycles elapsed and time since last completion
            if last_clock_cycle is not None:
                cycles_elapsed = current_clock_cycle - last_clock_cycle
                time_since_last = completion_time - last_completion_time
                print(
                    f"[Step {step}]   Clock cycles elapsed since last step: {cycles_elapsed}"
                )
                print(
                    f"[Step {step}]   Time since last completion: {time_since_last:.2f}s"
                )
                if cycles_elapsed == 1:
                    print(f"[Step {step}]   ✓ Perfect! Only 1 clock cycle used.")
                else:
                    print(
                        f"[Step {step}]   ⚠️  Used {cycles_elapsed} clock cycles (should be 1)!"
                    )

            last_completion_time = completion_time
            last_clock_cycle = current_clock_cycle

        # Store current futures for next iteration
        pending_futures = (fwdbwd_future, optim_future)
        prev_submit_start = submit_start

    # Wait for the last batch to complete
    if pending_futures is not None:
        print(f"\n[Final] Waiting for step {num_steps - 1} to complete...")
        fwdbwd_result = await pending_futures[0]
        optim_result = await pending_futures[1]

        # Extract metrics (clock cycle is in fwdbwd_result.metrics)
        fwdbwd_metrics = fwdbwd_result.metrics
        current_clock_cycle = fwdbwd_metrics["clock_cycle:unique"]
        loss = fwdbwd_metrics["loss:sum"]

        if first_clock_cycle is None:
            first_clock_cycle = current_clock_cycle

        completion_time = time.time()
        final_duration = completion_time - prev_submit_start

        print(f"[Final] ✓ Step {num_steps - 1} completed in {final_duration:.2f}s")
        print(f"[Final]   Loss: {loss:.4f}")
        print(f"[Final]   Clock cycle: {current_clock_cycle}")

        # Calculate and display clock cycles elapsed and time since last completion
        if last_clock_cycle is not None:
            cycles_elapsed = current_clock_cycle - last_clock_cycle
            time_since_last = completion_time - last_completion_time
            print(f"[Final]   Clock cycles elapsed since last step: {cycles_elapsed}")
            print(f"[Final]   Time since last completion: {time_since_last:.2f}s")
            if cycles_elapsed == 1:
                print("[Final]   ✓ Perfect! Only 1 clock cycle used.")
            else:
                print(f"[Final]   ⚠️  Used {cycles_elapsed} clock cycles (should be 1)!")

    total_time = time.time() - start_time
    total_clock_cycles = current_clock_cycle - first_clock_cycle

    print("\n" + "=" * 70)
    print(f"Pipelined training completed: {num_steps} steps")
    print(f"  Total time: {total_time:.2f}s")
    print(f"  Total clock cycles used: {total_clock_cycles}")
    print("=" * 70 + "\n")

    return {"total_time": total_time, "total_clock_cycles": total_clock_cycles}


if __name__ == "__main__":
    print("\n" + "=" * 70)

```

--------------------------------

### WeightsInfoResponse Object

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Provides minimal information required for loading public checkpoints.

```APIDOC
## WeightsInfoResponse Object

### Description
Minimal information for loading public checkpoints.
```

--------------------------------

### Run RL Training Loop (Python)

Source: https://tinker-docs.thinkingmachines.ai/rl/rl-loops

Executes the simple Reinforcement Learning training loop script from the command line. This script is designed for educational purposes to demonstrate RL training mechanics without relying on external environment classes. It produces output metrics to a specified directory.

```python
python -m tinker_cookbook.recipes.rl_loop
```

--------------------------------

### Train Pairwise Preference Model (Bash)

Source: https://tinker-docs.thinkingmachines.ai/llms-full

This command initiates supervised learning to train a model for pairwise comparisons using the Anthropic HHH dataset. It requires specifying the log path, dataset name, model name, and learning rate. The output includes the path to the final checkpoint.

```bash
model_name=meta-llama/Llama-3.1-8B-Instruct
python -m tinker_cookbook.supervised.train_cli \
    log_path=/tmp/tinker-examples/hhh-pm \
    dataset=hhh \
    model_name=$model_name \
    learning_rate=4e-4
```

--------------------------------

### Download Weights via Tinker SDK (Python)

Source: https://tinker-docs.thinkingmachines.ai/download-weights

This snippet demonstrates how to download checkpoint weights programmatically using the Tinker Python SDK. It involves creating a service client, a REST client, obtaining a signed URL for the checkpoint archive, and then downloading the archive using `urllib.request.urlretrieve`. The downloaded file will be named `archive.tar`.

```python
import tinker
import urllib.request

sc = tinker.ServiceClient()
rc = sc.create_rest_client()
future = rc.get_checkpoint_archive_url_from_tinker_path("tinker://<unique_id>/sampler_weights/final")
checkpoint_archive_url_response = future.result()

# `checkpoint_archive_url_response.url` is a signed URL that can be downloaded
# until checkpoint_archive_url_response.expires
urllib.request.urlretrieve(checkpoint_archive_url_response.url, "archive.tar")
```

--------------------------------

### Create Training Client From State

Source: https://tinker-docs.thinkingmachines.ai/api-reference/serviceclient

Initializes a TrainingClient from previously saved model weights. This is useful for resuming training from a checkpoint.

```python
# Resume training from a checkpoint
training_client = service_client.create_training_client_from_state(
    "tinker://run-id/weights/checkpoint-001"
)
# Continue training from the loaded state
```

--------------------------------

### Complete Reinforcement Learning Training Loop (Python)

Source: https://tinker-docs.thinkingmachines.ai/llms-full

This asynchronous Python function, `rl_loop`, orchestrates the complete reinforcement learning training process. It sets up the dataset, training client, and logging. The loop iterates through batches, creating a policy, generating rollouts, processing trajectory data, and updating model parameters via the `train_step` function. It also logs metrics at each step. Dependencies include `time`, `ml_log`, `misc_utils`, `compute_trajectory_metrics`, and Tinker's ecosystem.

```python
import time
from tinker_cookbook.utils import ml_log
from tinker_cookbook.utils.misc_utils import timed
from tinker_cookbook.rl.metric_util import compute_trajectory_metrics

async def rl_loop():
    """Complete RL training loop for Hendrycks Math problems."""

    # Setup dataset
    dataset_builder = MathDatasetBuilder(
        batch_size=64,
        group_size=32,
        model_name_for_tokenizer="meta-llama/Llama-3.1-8B",
        renderer_name="llama3",
        convo_prefix="standard"
    )
    train_dataset, test_dataset = dataset_builder()

    # Setup training client
    service_client = tinker.ServiceClient()
    training_client = await service_client.create_lora_training_client_async(
        "meta-llama/Llama-3.1-8B", rank=32
    )

    # Setup logging
    log_dir = str("~/experiments/math-rl")

    num_batches = len(train_dataset)
    learning_rate = 1e-5

    #  Main training loop
    for i_batch in range(num_batches):
        # Setup metrics for logging
        t_start = time.time()
        metrics = {
            "progress/batch": i_batch,
            "optim/lr": learning_rate,
            "progress/done_frac": (i_batch + 1) / num_batches,
        }

        # 1. Create policy with current weights
        policy = await get_policy(i_batch)

        # 2. Generate rollouts
        with timed("generate_rollouts", metrics):
            # Generate rollouts: 64 groups × 32 environments = 2,048 total rollouts
            trajectory_groups_P, taglist_P = await generate_rollouts(i_batch, policy)

        # Compute trajectory metrics
        metrics.update(compute_trajectory_metrics(trajectory_groups_P, taglist_P))

        # 3. Process trajectory data into training examples
        data_D, _metadata_D = process_trajectory_groups(trajectory_groups_P)

        # 4. Update model parameters
        await train_step(data_D, training_client, learning_rate)

        # Log metrics
        metrics["time/total"] = time.time() - t_start
        ml_logger.log_metrics(metrics, step=i_batch)
```

--------------------------------

### POST /load_state_with_optimizer_async

Source: https://tinker-docs.thinkingmachines.ai/api-reference/trainingclient

Asynchronously loads model weights and optimizer state from a checkpoint. This is an asynchronous operation.

```APIDOC
## POST /load_state_with_optimizer_async

### Description
Asynchronously loads model weights and optimizer state from a checkpoint. This is an asynchronous operation.

### Method
POST

### Endpoint
/load_state_with_optimizer_async

### Parameters
#### Request Body
- **path** (str) - Required - Tinker path to saved weights (e.g., "tinker://run-id/weights/checkpoint-001").

### Response
#### Success Response (200)
- **response** (APIFuture[types.LoadWeightsResponse]) - An APIFuture containing the load response.

### Request Example
```python
# Resume training asynchronously with optimizer state
try:
    load_future = await training_client.load_state_with_optimizer_async(
        "tinker://run-id/weights/checkpoint-001"
    )
    await load_future
    print("Async model and optimizer state loading initiated.")
    # Continue training with restored optimizer momentum
except Exception as e:
    print(f"An error occurred during async load with optimizer: {e}")
```

### Response Example
```json
{
  "message": "Async model and optimizer state loading initiated."
}
```
```

--------------------------------

### Create Training Client From State

Source: https://tinker-docs.thinkingmachines.ai/api-reference/serviceclient

Creates a TrainingClient instance from previously saved model weights, allowing you to resume training or inference from a specific checkpoint.

```APIDOC
## Create Training Client From State

### Description
Creates a `TrainingClient` instance loaded with weights from a specified path, enabling the resumption of training or inference from a saved state.

### Method
`create_training_client_from_state`

### Endpoint
N/A (Client-side method)

### Parameters
#### Path Parameters
N/A

#### Query Parameters
N/A

#### Request Body
- **path** (str) - Required - Tinker path to saved weights (e.g., "tinker://run-id/weights/checkpoint-001").
- **user_metadata** (dict[str, str] | None) - Optional - Metadata to attach to the new training run.

### Request Example
```python
# Resume training from a checkpoint
training_client = service_client.create_training_client_from_state(
    "tinker://run-id/weights/checkpoint-001"
)
# Continue training from the loaded state
```

### Response
#### Success Response (200)
- **TrainingClient** (object) - A `TrainingClient` instance loaded with the specified weights.
```

```APIDOC
## Create Training Client From State (Async)

### Description
Asynchronous version of `create_training_client_from_state`. Creates a `TrainingClient` instance loaded with weights from a specified path.

### Method
`create_training_client_from_state_async`

### Endpoint
N/A (Client-side method)

### Parameters
#### Path Parameters
N/A

#### Query Parameters
N/A

#### Request Body
- **path** (str) - Required - Tinker path to saved weights (e.g., "tinker://run-id/weights/checkpoint-001").
- **user_metadata** (dict[str, str] | None) - Optional - Metadata to attach to the new training run.

### Request Example
```python
training_client = await service_client.create_training_client_from_state_async(
    "tinker://run-id/weights/checkpoint-001"
)
```

### Response
#### Success Response (200)
- **TrainingClient** (object) - A `TrainingClient` instance loaded with the specified weights.
```

--------------------------------

### Create LoRA Training Client Async

Source: https://tinker-docs.thinkingmachines.ai/api-reference/serviceclient

Asynchronous version of create_lora_training_client. Enables non-blocking creation of a TrainingClient for LoRA fine-tuning.

```python
async def create_lora_training_client_async(
        base_model: str,
        rank: int = 32,
        seed: int | None = None,
        train_mlp: bool = True,
        train_attn: bool = True,
        train_unembed: bool = True,
        user_metadata: dict[str, str] | None = None) -> TrainingClient:
    # Implementation details omitted for brevity
```

--------------------------------

### Load Model Weights and Optimizer State

Source: https://tinker-docs.thinkingmachines.ai/api-reference/trainingclient

Loads both model weights and the optimizer state from a specified checkpoint path. This is crucial for resuming training exactly where it left off, including optimizer momentum. It returns an APIFuture with the load response and operates synchronously.

```python
def load_state_with_optimizer(
        path: str) -> APIFuture[types.LoadWeightsResponse]:
    """
    Load model weights and optimizer state from a checkpoint.
    Args:
      * `path`: Tinker path to saved weights (e.g., "tinker://run-id/weights/checkpoint-001")


    Returns:
      * `APIFuture` containing the load response
    """
    pass
```

--------------------------------

### Async Sampling Client Creation

Source: https://tinker-docs.thinkingmachines.ai/api-reference/serviceclient

Creates an asynchronous client for sampling operations. This is the async version of create_sampling_client.

```APIDOC
## create_sampling_client_async

### Description
Asynchronous version of create_sampling_client. Used for sampling operations.

### Method
ASYNC FUNCTION

### Endpoint
N/A (Client Initialization)

### Parameters
#### Path Parameters
None

#### Query Parameters
None

#### Request Body
None

### Request Example
```python
async def main():
    sampling_client = await create_sampling_client_async(model_path="/path/to/model")
    # Use sampling_client here
```

### Response
#### Success Response
- **SamplingClient** (object) - An initialized sampling client instance.

#### Response Example
```json
{
  "message": "SamplingClient created successfully"
}
```
```

--------------------------------

### Asynchronously Load Model Weights and Optimizer State

Source: https://tinker-docs.thinkingmachines.ai/api-reference/trainingclient

An asynchronous version of `load_state_with_optimizer`. It loads model weights and optimizer state from a checkpoint path without blocking, returning an APIFuture for the operation. This enables seamless resumption of training in async applications.

```python
async def load_state_with_optimizer_async(
        path: str) -> APIFuture[types.LoadWeightsResponse]:
    """
    Async version of load_state_with_optimizer.
    """
    pass
```

--------------------------------

### Create LoRA Training Client

Source: https://tinker-docs.thinkingmachines.ai/api-reference/serviceclient

Creates a TrainingClient instance specifically configured for LoRA fine-tuning of a specified base model. Allows customization of LoRA rank and trainable layers.

```APIDOC
## Create LoRA Training Client

### Description
Creates a `TrainingClient` instance for LoRA fine-tuning. You can specify the base model, LoRA rank, and which layers (MLP, attention, unembedding) to train.

### Method
`create_lora_training_client`

### Endpoint
N/A (Client-side method)

### Parameters
#### Path Parameters
N/A

#### Query Parameters
N/A

#### Request Body
- **base_model** (str) - Required - Name of the base model to fine-tune (e.g., "Qwen/Qwen2.5-7B").
- **rank** (int) - Optional - LoRA rank controlling the size of adaptation matrices (default 32).
- **seed** (int | None) - Optional - Random seed for initialization. None means random seed.
- **train_mlp** (bool) - Optional - Whether to train MLP layers (default True).
- **train_attn** (bool) - Optional - Whether to train attention layers (default True).
- **train_unembed** (bool) - Optional - Whether to train unembedding layers (default True).
- **user_metadata** (dict[str, str] | None) - Optional - Metadata to attach to the training run.

### Request Example
```python
training_client = service_client.create_lora_training_client(
    base_model="Qwen/Qwen2.5-7B",
    rank=16,
    train_mlp=True,
    train_attn=True
)
# Now use training_client.forward_backward() to train
```

### Response
#### Success Response (200)
- **TrainingClient** (object) - A client instance configured for LoRA training.
```

```APIDOC
## Create LoRA Training Client (Async)

### Description
Asynchronous version of `create_lora_training_client`. Creates a `TrainingClient` instance for LoRA fine-tuning.

### Method
`create_lora_training_client_async`

### Endpoint
N/A (Client-side method)

### Parameters
#### Path Parameters
N/A

#### Query Parameters
N/A

#### Request Body
- **base_model** (str) - Required - Name of the base model to fine-tune (e.g., "Qwen/Qwen2.5-7B").
- **rank** (int) - Optional - LoRA rank controlling the size of adaptation matrices (default 32).
- **seed** (int | None) - Optional - Random seed for initialization. None means random seed.
- **train_mlp** (bool) - Optional - Whether to train MLP layers (default True).
- **train_attn** (bool) - Optional - Whether to train attention layers (default True).
- **train_unembed** (bool) - Optional - Whether to train unembedding layers (default True).
- **user_metadata** (dict[str, str] | None) - Optional - Metadata to attach to the training run.

### Request Example
```python
training_client = await service_client.create_lora_training_client_async(
    base_model="Qwen/Qwen2.5-7B",
    rank=16
)
```

### Response
#### Success Response (200)
- **TrainingClient** (object) - A client instance configured for LoRA training.
```

--------------------------------

### Generate Prompt Distillation Data using Python

Source: https://tinker-docs.thinkingmachines.ai/supervised-learning/prompt-distillation

This script generates a distillation dataset for language classification. It uses a configured teacher model to create query-response pairs, saving them to a specified JSONL file. This data is crucial for training the student model.

```bash
python -m tinker_cookbook.recipes.prompt_distillation.create_data \
  output_file=/tmp/tinker-datasets/prompt_distillation_lang.jsonl
```

--------------------------------

### CheckpointsListResponse Object

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Response containing a list of available model checkpoints and pagination cursor.

```APIDOC
## CheckpointsListResponse Object

### Description
List of available model checkpoints.

### Fields
- **checkpoints** (list) - List of available model checkpoints for the model.
- **cursor** (object) - Pagination cursor information (None for unpaginated responses).
```

--------------------------------

### Asynchronous Text Generation with SamplingClient (Python)

Source: https://tinker-docs.thinkingmachines.ai/api-reference/samplingclient

Provides the asynchronous version of the text generation functionality using `sample_async`. This method is suitable for non-blocking operations in an async environment. It takes similar arguments to the synchronous `sample` method.

```python
async def generate_text_async(sampling_client, tokenizer):
    prompt = types.ModelInput.from_ints(tokenizer.encode("The weather today is"))
    params = types.SamplingParams(max_tokens=20, temperature=0.7)
    result = await sampling_client.sample_async(prompt=prompt, sampling_params=params, num_samples=1)
    for sample in result.samples:
        print(tokenizer.decode(sample.tokens))
```

--------------------------------

### CheckpointArchiveUrlResponse Object

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Contains a signed URL for downloading a checkpoint archive and its expiration time.

```APIDOC
## CheckpointArchiveUrlResponse Object

### Description
Provides a signed URL to download a checkpoint archive.

### Fields
- **url** (str) - Signed URL to download the checkpoint archive.
- **expires** (int) - Unix timestamp when the signed URL expires, if available.
```

--------------------------------

### Publish Model Checkpoint using Tinker CLI

Source: https://tinker-docs.thinkingmachines.ai/publish-weights

This command publishes a specified model checkpoint, making it available for other tinker users. The checkpoint path must be in the format 'tinker://<run_id>/weights/<checkpoint_id>'. This action allows community sharing of trained models.

```bash
tinker checkpoint publish $TINKER_CHECKPOINT_PATH
```

--------------------------------

### Python GetServerCapabilitiesResponse Class

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Response indicating the models supported by the server.

```python
class GetServerCapabilitiesResponse(BaseModel):
    supported_models: List[SupportedModel]
```

--------------------------------

### Run Standard Evaluations with Inspect AI

Source: https://tinker-docs.thinkingmachines.ai/evals

This script evaluates models using Tinker's internal sampling functionality with the Inspect AI library. It requires model paths, names, tasks, and renderer names as input. Supported tasks include 'ifeval' and 'mmlu_0_shot'.

```bash
MODEL_PATH=tinker://FIXME # YOUR MODEL PATH HERE
python -m tinker_cookbook.eval.run_inspect_evals \
    model_path=$MODEL_PATH \
    model_name=MODEL_NAME # YOUR MODEL_NAME HERE \
    tasks=inspect_evals/ifeval,inspect_evals/mmlu_0_shot \
    renderer_name=RENDERER_NAME # YOUR RENDERER_NAME HERE
```

--------------------------------

### Construct Policy with TinkerTokenCompleter in Python

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Creates a policy completer for RL algorithms by saving training weights and wrapping a sampling client. The function saves a model checkpoint at each training step, initializes a sampling client from the checkpoint path, and returns a TinkerTokenCompleter configured with a 512-token generation limit. This enables on-policy data generation during training.

```python
import tinker
from tinker_cookbook.completers import TinkerTokenCompleter

service_client = tinker.ServiceClient()
training_client = await service_client.create_lora_training_client_async(
        base_model="meta-llama/Llama-3.1-8B", rank=32
    )

async def get_policy(step: int):
    # Save a checkpoint that you can use for sampling
    sampling_path = training_client.save_weights_for_sampler(name="xxxx").result().path

    # Create a sampling client with that checkpoint
    sampling_client = service_client.create_sampling_client(model_path=sampling_path) #

    # Wrap in completer interface for RL algorithms
    return TinkerTokenCompleter(
        sampling_client=sampling_client, 
        max_tokens=512
    )
```

--------------------------------

### Create Sampling Client for Text Generation

Source: https://tinker-docs.thinkingmachines.ai/api-reference/serviceclient

Creates a SamplingClient used for text generation tasks. It can be configured using either a base model name or the path to saved model weights.

```python
# Use a base model
sampling_client = service_client.create_sampling_client(
    base_model="Qwen/Qwen2.5-7B"
)

# Or use saved weights
sampling_client = service_client.create_sampling_client(
    model_path="tinker://run-id/weights/checkpoint-001"
)
```

--------------------------------

### Construct RL Dataset with MathDatasetBuilder

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Demonstrates how to construct training and testing datasets using MathDatasetBuilder. This class creates structured batches of mathematical problems for RL training, specifying batch size, group size, and model/renderer names.

```python
from tinker_cookbook.rl.math_env import MathDatasetBuilder

dataset_builder = MathDatasetBuilder(
    batch_size=64,           # 64 problem groups per training batch
    group_size=32,           # 32 solution attempts per problem
    model_name_for_tokenizer="meta-llama/Llama-3.1",
    renderer_name="llama3",
    convo_prefix="standard"  # Includes few-shot examples
)

train_dataset, test_dataset = dataset_builder()
```

--------------------------------

### OptimStepResponse Model for Optimization Metrics

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Pydantic model for capturing optional optimization metrics as string-keyed float dictionaries. Provides a standardized response format for training steps or fine-tuning operations. Metrics are fully optional and default to None when not provided.

```python
class OptimStepResponse(BaseModel):
    metrics: Optional[Dict[str, float]] = None
    """Optimization step metrics as key-value pairs"""
```

--------------------------------

### Create Sampling Client

Source: https://tinker-docs.thinkingmachines.ai/api-reference/serviceclient

Creates a SamplingClient for text generation tasks. It can be initialized with either a base model name or a path to saved model weights.

```APIDOC
## Create Sampling Client

### Description
Creates a `SamplingClient` configured for text generation and inference. You can specify either a `base_model` or `model_path`.

### Method
`create_sampling_client`

### Endpoint
N/A (Client-side method)

### Parameters
#### Path Parameters
N/A

#### Query Parameters
N/A

#### Request Body
- **model_path** (str | None) - Optional - Path to saved model weights (e.g., "tinker://run-id/weights/checkpoint-001").
- **base_model** (str | None) - Optional - Name of base model to use (e.g., "Qwen/Qwen2.5-7B").
- **retry_config** (RetryConfig | None) - Optional - Configuration for retrying failed requests.

### Request Example
```python
# Use a base model
sampling_client = service_client.create_sampling_client(
    base_model="Qwen/Qwen2.5-7B"
)

# Or use saved weights
sampling_client = service_client.create_sampling_client(
    model_path="tinker://run-id/weights/checkpoint-001"
)
```

### Response
#### Success Response (200)
- **SamplingClient** (object) - A `SamplingClient` instance configured for text generation.

### Error Handling
- **ValueError**: If neither `model_path` nor `base_model` is provided.
```

--------------------------------

### Create LoRA Training Client

Source: https://tinker-docs.thinkingmachines.ai/api-reference/serviceclient

Creates a TrainingClient specifically configured for LoRA fine-tuning. This method requires the base model name and allows customization of LoRA parameters and layer training.

```python
training_client = service_client.create_lora_training_client(
    base_model="Qwen/Qwen2.5-7B",
    rank=16,
    train_mlp=True,
    train_attn=True
)
# Now use training_client.forward_backward() to train
```

--------------------------------

### Implement Model Training Step with Importance Sampling Loss (Python)

Source: https://tinker-docs.thinkingmachines.ai/llms-full

This Python function, `train_step`, performs a single training step for a reinforcement learning model using the importance sampling loss. It takes a list of data samples, a Tinker training client, and a learning rate as input. It executes a forward-backward pass and an optimizer step asynchronously, returning the results of these operations. Dependencies include `typing`, `torch`, `tinker`, and specific modules from `tinker.types` and `tinker_cookbook.rl.train`.

```python
from typing import List
import torch
import tinker
from tinker import types
from tinker_cookbook.rl.train import _remove_mask

async def train_step(
    data_D: List[types.Datum],
    training_client: tinker.TrainingClient,
    learning_rate: float,
) -> List[torch.Tensor]:
    """Train the model on collected trajectories."""
    # Forward-backward pass on all data
    fwd_bwd_future = await training_client.forward_backward_async(
        list(map(_remove_mask, data_D)), loss_fn="importance_sampling"
    )
    # Optimizer step
    adam_params = types.AdamParams(learning_rate=learning_rate, beta1=0.9, beta2=0.95, eps=1e-8)
    optim_step_future = await training_client.optim_step_async(adam_params)
    # Wait for results
    fwd_bwd_result = await fwd_bwd_future.result_async()
    _optim_step_result = await optim_step_future.result_async()
```

--------------------------------

### Saving Full Training State

Source: https://tinker-docs.thinkingmachines.ai/save-load

Saves the model weights and the optimizer state, allowing for a full resumption of training from the checkpoint.

```APIDOC
## POST /save_state

### Description
Saves the model weights and the optimizer state to fully resume training later.

### Method
POST

### Endpoint
`/save_state`

### Parameters
#### Query Parameters
- **name** (string) - Required - A string to identify the checkpoint (e.g., "0010", "final_checkpoint").

### Request Example
```json
{
  "name": "0010"
}
```

### Response
#### Success Response (200)
- **path** (string) - The fully-qualified path to the saved checkpoint (e.g., "tinker://<model_id>/<name>").

#### Response Example
```json
{
  "path": "tinker://my-model-id/0010"
}
```
```

--------------------------------

### Loading Training State

Source: https://tinker-docs.thinkingmachines.ai/save-load

Loads previously saved model weights and optimizer state to resume training.

```APIDOC
## POST /load_state

### Description
Loads the model weights and optimizer state from a given checkpoint path to resume training.

### Method
POST

### Endpoint
`/load_state`

### Parameters
#### Request Body
- **path** (string) - Required - The fully-qualified path to the checkpoint to load (obtained from `save_state` or `save_weights_for_sampler`).

### Request Example
```json
{
  "path": "tinker://my-model-id/0010"
}
```

### Response
#### Success Response (200)
This endpoint typically returns no content on success, indicating the state has been loaded.

#### Response Example
(No content)
```

--------------------------------

### Verify Checkpoint Publication Status with Tinker CLI

Source: https://tinker-docs.thinkingmachines.ai/publish-weights

This command retrieves information about a specific checkpoint. It is used to confirm if a checkpoint has been successfully published by checking the 'Public' property in the output. The output displays various details about the checkpoint.

```bash
tinker checkpoint info tinker://14bdf3a1-0b95-55c7-8659-5edb1bc870af/weights/checkpoint_id_to_publish
```

--------------------------------

### POST /checkpoints/publish

Source: https://tinker-docs.thinkingmachines.ai/api-reference/restclient

Publishes a checkpoint to make it publicly accessible.

```APIDOC
## POST /checkpoints/publish

### Description
Publish a checkpoint to make it public. This action changes the visibility of a checkpoint, allowing broader access.

### Method
POST

### Endpoint
`/checkpoints/publish`

### Parameters
#### Request Body
*The request body structure for publishing a checkpoint is not explicitly defined in the provided text. It likely requires the `training_run_id` and `checkpoint_id`.*
- **training_run_id** (string) - Required - The ID of the training run.
- **checkpoint_id** (string) - Required - The ID of the checkpoint to publish.

### Request Example
```python
# Assuming rest_client is initialized
# The exact method call might be publish_checkpoint_from_tinker_path
# and the parameters might differ slightly based on implementation details.
# Example assuming a direct publish call:
# rest_client.publish_checkpoint("run-id", "checkpoint-to-publish")

# Using publish_checkpoint_from_tinker_path as described:
# rest_client.publish_checkpoint_from_tinker_path("tinker://run-id/weights/checkpoint-001")
```

### Response
#### Success Response (200)
*The response details for a successful publish operation are not specified. It might return a confirmation message or simply a success status.* 

#### Response Example
*Example based on common API patterns:*
```json
{
  "message": "Checkpoint published successfully."
}
```
```

--------------------------------

### Asynchronously Load Model Weights from a Saved Checkpoint

Source: https://tinker-docs.thinkingmachines.ai/api-reference/trainingclient

Provides an asynchronous method to load model weights from a checkpoint using its Tinker path. This allows for loading weights without interrupting the main execution flow, returning an APIFuture for the load operation.

```python
async def load_state_async(path: str) -> APIFuture[types.LoadWeightsResponse]:
    """
    Async version of load_state.
    """
    pass
```

--------------------------------

### TrainingRun Object

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Details the `TrainingRun` object, which contains information about a specific training process.

```APIDOC
## TrainingRun Object

### Description
Contains information about a specific training run.

### Fields

- **training_run_id** (string) - The unique identifier for the training run.
- **base_model** (string) - The base model name this model is derived from.
- **model_owner** (string) - The owner/creator of this model.
- **is_lora** (boolean) - Whether this model uses LoRA (Low-Rank Adaptation).
- **corrupted** (boolean) - Whether the model is in a corrupted state.
- **lora_rank** (integer) - The LoRA rank if this is a LoRA model, null otherwise.
- **last_request_time** (string) - The timestamp of the last request made to this model.
- **last_checkpoint** (string) - The most recent training checkpoint, if available.
- **last_sampler_checkpoint** (string) - The most recent sampler checkpoint, if available.
- **user_metadata** (object) - Optional metadata about this training run, set by the end-user.
```

--------------------------------

### POST /load_state

Source: https://tinker-docs.thinkingmachines.ai/api-reference/trainingclient

Loads model weights from a saved checkpoint. This is a synchronous operation.

```APIDOC
## POST /load_state

### Description
Loads model weights from a saved checkpoint. This is a synchronous operation.

### Method
POST

### Endpoint
/load_state

### Parameters
#### Request Body
- **path** (str) - Required - Tinker path to saved weights (e.g., "tinker://run-id/weights/checkpoint-001").

### Response
#### Success Response (200)
- **response** (types.LoadWeightsResponse) - The load response.

### Request Example
```python
# Load checkpoint to continue training
load_future = training_client.load_state("tinker://run-id/weights/checkpoint-001")
await load_future
# Continue training from loaded state
```

### Response Example
```json
{
  "message": "Model weights loaded successfully."
}
```
```

--------------------------------

### Create Sampling Client Asynchronously (Python)

Source: https://tinker-docs.thinkingmachines.ai/api-reference/trainingclient

Asynchronously creates a SamplingClient for inference. Requires a model path and optionally accepts retry configuration. This function is used when non-blocking operations are preferred.

```python
async def create_sampling_client_async(
        model_path: str,
        retry_config: RetryConfig | None = None) -> SamplingClient:
    # Implementation details omitted for brevity
```

--------------------------------

### Performance Tips: Overlapping Requests

Source: https://tinker-docs.thinkingmachines.ai/llms-full

To achieve optimal performance, submit your next request while the current one is processing. This is crucial for Tinker's clock cycle-based training.

```APIDOC
## Performance tips: overlap requests

For best performance, you should aim to submit your next request while the current one is running. Doing so is more important with Tinker than with other training systems because Tinker training runs on discrete [clock cycles](./under-the-hood#clock-cycles) (~10 seconds each). If you don't have a request queued when a cycle starts, you'll miss that cycle entirely.

**Example pattern for overlapping requests:**
```python
# Submit first request
future1 = await client.forward_backward_async(batch1, loss_fn)

# Submit second request immediately (don't wait for first to finish)
future2 = await client.forward_backward_async(batch2, loss_fn)

# Now retrieve results
result1 = await future1.result_async()
result2 = await future2.result_async()
```
```

--------------------------------

### Publish Checkpoint Asynchronously from Tinker Path

Source: https://tinker-docs.thinkingmachines.ai/api-reference/restclient

Asynchronously publishes a checkpoint referenced by its tinker path, making it publicly accessible. Returns None upon successful publication. This is the asynchronous counterpart to `publish_checkpoint_from_tinker_path`.

```python
async def publish_checkpoint_from_tinker_path_async(tinker_path: str) -> None:
    """
    Async version of publish_checkpoint_from_tinker_path.
    """
    pass
```

--------------------------------

### Create a Sampling Client from Saved Weights

Source: https://tinker-docs.thinkingmachines.ai/api-reference/trainingclient

Initializes and returns a SamplingClient configured with weights loaded from a specified Tinker path. Optionally, it accepts a RetryConfig for handling request retries. This function is synchronous.

```python
def create_sampling_client(
        model_path: str,
        retry_config: RetryConfig | None = None) -> SamplingClient:
    """
    Create a SamplingClient from saved weights.
    Args:
      * `model_path`: Tinker path to saved weights
      * `retry_config`: Optional configuration for retrying failed requests


    Returns:
      * `SamplingClient` configured with the specified weights
    """
    pass
```

--------------------------------

### POST /load_state_async

Source: https://tinker-docs.thinkingmachines.ai/api-reference/trainingclient

Asynchronously loads model weights from a saved checkpoint. This is an asynchronous operation.

```APIDOC
## POST /load_state_async

### Description
Asynchronously loads model weights from a saved checkpoint. This is an asynchronous operation.

### Method
POST

### Endpoint
/load_state_async

### Parameters
#### Request Body
- **path** (str) - Required - Tinker path to saved weights (e.g., "tinker://run-id/weights/checkpoint-001").

### Response
#### Success Response (200)
- **response** (APIFuture[types.LoadWeightsResponse]) - An APIFuture containing the load response.

### Request Example
```python
# Load checkpoint asynchronously to continue training
try:
    load_future = await training_client.load_state_async("tinker://run-id/weights/checkpoint-001")
    await load_future
    print("Async model state loading initiated.")
    # Continue training from loaded state
except Exception as e:
    print(f"An error occurred during async load: {e}")
```

### Response Example
```json
{
  "message": "Async model state loading initiated."
}
```
```

--------------------------------

### List Training Runs in Python

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Represents the response object for listing training runs. It contains a list of training runs and pagination cursor information.

```python
class TrainingRunsResponse(BaseModel):
    training_runs: List[Any]
    cursor: Optional[Any]
```

--------------------------------

### SampleResponse Model for Sampling Results

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Container for model sampling responses with multiple generated sequences and optional prompt log probabilities. Includes type discrimination for response routing and supports batch generation scenarios. Prompt logprobs are only populated when explicitly requested in the sampling configuration.

```python
class SampleResponse(BaseModel):
    sequences: Sequence[SampledSequence]

    type: Literal["sample"] = "sample"

    prompt_logprobs: Optional[List[Optional[float]]] = None
    """
    If prompt_logprobs was set to true in the request, logprobs are computed for
    every token in the prompt. The `prompt_logprobs` response contains a float32
    value for every token in the prompt.
    """
```

--------------------------------

### Create Sampling Session Request

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Defines the structure for creating a sampling session, including optional base model and model path.

```APIDOC
## CreateSamplingSessionRequest Objects

```
class CreateSamplingSessionRequest(StrictBase)
```

### Description

Represents the request object for creating a new sampling session.

### Parameters

#### Request Body

- **session_id** (string) - Required - The session ID to create the sampling session within.
- **sampling_session_seq_id** (integer) - Required - Sequence ID for the sampling session within the session.
- **base_model** (string) - Optional - Optional base model name to sample from. Is inferred from model_path, if provided. If sampling against a base model, this is required.
- **model_path** (string) - Optional - Optional tinker:// path to your model weights or LoRA weights. If not provided, samples against the base model.
```

--------------------------------

### Using CustomEvaluator with Toy Dataset and Grader in Python

Source: https://tinker-docs.thinkingmachines.ai/evals

This Python code demonstrates how to instantiate and use the `CustomEvaluator`. It defines a sample dataset and a grading function, then sets up a `SamplingClient` and runs the evaluation. The results are printed to the console. Requires `asyncio` for running asynchronous code.

```python
import asyncio

QA_DATASET = [
    {"input": "What is the capital of France?", "output": "Paris"},
    {"input": "What is the capital of Germany?", "output": "Berlin"},
    {"input": "What is the capital of Italy?", "output": "Rome"},
]

def grader_fn(response: str, target: str) -> bool:
    return target.lower() in response.lower()

evaluator = CustomEvaluator(
    dataset=QA_DATASET,
    grader_fn=grader_fn,
    renderer_name="llama3",
    model_name="meta-llama/Llama-3.1-8B-Instruct",

)

service_client = tinker.ServiceClient()
sampling_client = service_client.create_sampling_client(base_model="meta-llama/Llama-3.1-8B-Instruct")

async def main():
    result = await evaluator(sampling_client)
    print(result)

asyncio.run(main())

```

--------------------------------

### SampleRequest Object

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Request object for generating samples, specifying the number of samples.

```APIDOC
## SampleRequest Object

### Description
Request to generate samples.

### Fields
- **num_samples** (int) - Number of samples to generate.
```

--------------------------------

### Tinker Client Sync vs. Async Methods

Source: https://tinker-docs.thinkingmachines.ai/async

Demonstrates the naming convention for synchronous and asynchronous methods in Tinker's ServiceClient, TrainingClient, SamplingClient, and RestClient. Async methods append '_async' to their names.

```python
client.create_lora_training_client()
client.forward()
client.sample()
client.list_training_run_ids()

client.create_lora_training_client_async()
client.forward_async()
client.sample_async()
client.list_training_run_ids_async()
```

--------------------------------

### List Checkpoints for a Training Run

Source: https://tinker-docs.thinkingmachines.ai/api-reference/restclient

Lists all available checkpoints, including training and sampler checkpoints, for a given training run ID. Returns a Future containing a CheckpointsListResponse. Handles synchronous calls.

```python
def list_checkpoints(
    training_run_id: types.ModelID
) -> ConcurrentFuture[types.CheckpointsListResponse]:
    """
    List available checkpoints (both training and sampler).
    Args:
      * `training_run_id`: The training run ID to list checkpoints for


    Returns:
      * A `Future` containing the `CheckpointsListResponse` with available checkpoints
    """
    pass

# Example:
# future = rest_client.list_checkpoints("run-id")
# response = future.result()
# for checkpoint in response.checkpoints:
#     if checkpoint.checkpoint_type == "training":
#         print(f"Training checkpoint: {checkpoint.checkpoint_id}")
#     elif checkpoint.checkpoint_type == "sampler":
#         print(f"Sampler checkpoint: {checkpoint.checkpoint_id}")
```

--------------------------------

### Python GetInfoResponse Class

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Response structure for a 'get_info' request, containing model data, model ID, and optional LoRA configuration details.

```python
class GetInfoResponse(BaseModel):
    type: Optional[Literal["get_info"]] = None

    model_data: ModelData

    model_id: ModelID

    is_lora: Optional[bool] = None

    lora_rank: Optional[int] = None

    model_name: Optional[str] = None

    if PYDANTIC_V2:
        # allow fields with a `model_` prefix
        model_config = ConfigDict(protected_namespaces=tuple())
```

--------------------------------

### SamplingParams Configuration for Text Generation

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Comprehensive configuration class for controlling text generation sampling behavior. Supports temperature scaling, top-k and nucleus (top-p) sampling, stop sequences, token limits, and random seed specification. All parameters include sensible defaults enabling flexible generation control without requiring explicit configuration.

```python
class SamplingParams(BaseModel):
    max_tokens: Optional[int] = None
    """Maximum number of tokens to generate"""

    seed: Optional[int] = None
    """Random seed for reproducible generation"""

    stop: Union[str, Sequence[str], Sequence[int], None] = None
    """Stop sequences for generation"""

    temperature: float = 1
    """Sampling temperature"""

    top_k: int = -1
    """Top-k sampling parameter (-1 for no limit)"""

    top_p: float = 1
    """Nucleus sampling probability"""
```

--------------------------------

### LoadWeightsRequest Object

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Request object for loading model weights, specifying the path and whether to include optimizer state.

```APIDOC
## LoadWeightsRequest Object

### Description
Request to load model weights.

### Fields
- **path** (str) - A tinker URI for model weights at a specific step.
- **optimizer** (bool) - Whether to load optimizer state along with model weights.
```

--------------------------------

### Asynchronous Log Probability Computation (Python)

Source: https://tinker-docs.thinkingmachines.ai/api-reference/samplingclient

Presents the asynchronous counterpart, `compute_logprobs_async`, for calculating log probabilities. This non-blocking method is ideal for integration into asynchronous applications, allowing for efficient computation without halting execution.

```python
async def compute_logprobs_async_example(sampling_client, tokenizer):
    prompt = types.ModelInput.from_ints(tokenizer.encode("Hello world"))
    logprobs = await sampling_client.compute_logprobs_async(prompt)
    for i, logprob in enumerate(logprobs):
        if logprob is not None:
            print(f"Token {i}: logprob = {logprob:.4f}")
```

--------------------------------

### Create Sampling Client Async (Python)

Source: https://tinker-docs.thinkingmachines.ai/api-reference/serviceclient

Asynchronously creates a SamplingClient, which can be used for model sampling operations. It accepts optional model paths, base models, and retry configurations.

```python
async def create_sampling_client_async(
        model_path: str | None = None,
        base_model: str | None = None,
        retry_config: RetryConfig | None = None) -> SamplingClient
```

--------------------------------

### Load Public Weights using Tinker Python SDK

Source: https://tinker-docs.thinkingmachines.ai/publish-weights

This Python code snippet demonstrates how to load public model weights. It differs from loading private weights by using `create_lora_training_client` and then calling `load_state` on the returned client. This is necessary because training run metadata is private.

```python
ckpt_path = ...
base_model = ...
rank = ...

training_client = service_client.create_lora_training_client(base_model, rank)
training_client.load_state(cpkt_path).result()
```

--------------------------------

### LoraConfig Object

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Configuration object for LoRA (Low-Rank Adaptation) settings.

```APIDOC
## LoraConfig Object

### Description
Configuration parameters for LoRA (Low-Rank Adaptation).

### Fields

- **rank** (integer) - LoRA rank (dimension of low-rank matrices).
- **seed** (integer) - Seed used for initialization of LoRA weights. Useful for deterministic or reproducible initialization.
```

--------------------------------

### POST /optim_step

Source: https://tinker-docs.thinkingmachines.ai/api-reference/trainingclient

Updates model parameters using the Adam optimizer. This is a synchronous operation.

```APIDOC
## POST /optim_step

### Description
Updates model parameters using the Adam optimizer. This is a synchronous operation.

### Method
POST

### Endpoint
/optim_step

### Parameters
#### Request Body
- **adam_params** (types.AdamParams) - Required - Adam optimizer parameters (learning_rate, betas, eps, weight_decay)

### Response
#### Success Response (200)
- **response** (types.OptimStepResponse) - Details of the optimizer step response

### Request Example
```python
# First compute gradients
fwdbwd_future = training_client.forward_backward(data, "cross_entropy")
 
# Then update parameters
optim_future = training_client.optim_step(
    types.AdamParams(
        learning_rate=1e-4,
        weight_decay=0.01
    )
)
 
# Wait for both to complete
fwdbwd_result = await fwdbwd_future
optim_result = await optim_future
```

### Response Example
```json
{
  "message": "Optimizer step completed successfully."
}
```
```

--------------------------------

### Compute Forward and Backward Pass with Standard Loss in Python

Source: https://tinker-docs.thinkingmachines.ai/api-reference/trainingclient

Demonstrates calculating gradients by performing both forward and backward passes. This method is essential for training machine learning models. It returns an APIFuture containing outputs, loss, and gradients.

```python
data = [types.Datum(
    model_input=types.ModelInput.from_ints(tokenizer.encode("Hello")),
    loss_fn_inputs={"target_tokens": types.ModelInput.from_ints(tokenizer.encode("world"))}
)]

# Compute gradients
fwdbwd_future = training_client.forward_backward(data, "cross_entropy")

# Update parameters
optim_future = training_client.optim_step(
    types.AdamParams(learning_rate=1e-4)
)

fwdbwd_result = await fwdbwd_future
print(f"Loss: {fwdbwd_result.loss}")
```

--------------------------------

### Collecting and Processing SL Experiment Metrics in Python

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Reads metrics.jsonl files from experiment directories using glob and pandas, filters completed experiments, loads config metadata, and computes final loss values. Depends on pandas, glob, os, and json libraries. Inputs: Directory paths to metrics files; outputs: List of experiment data with learning rates and losses. Limitation: Assumes standard file structure and skips incomplete runs.

```python
from glob import glob
import pandas
import os
import json

data = []
for fname in sorted(glob(os.path.expanduser("/tmp/sft-lr-sweep/*/metrics.jsonl"))):
    df = pandas.read_json(fname, lines=True)
    # make sure the experiment is completed
    if len(df) == 0 or df["progress"].iloc[-1] < 0.98:
        continue
    config_fname = fname.replace("metrics.jsonl", "config.json")
    with open(config_fname, "rb") as f:
        metadata = json.load(f)
    data.append({
        "fname": fname,
        "learning_rate": metadata["learning_rate"],
        "final_loss": df["train_mean_nll"].iloc[-1].item()
    })
         
print(f"Read metrics for {len(data)} experiments")
```

--------------------------------

### CreateSamplingSessionResponse Object

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Structure for the response when creating a new sampling session.

```APIDOC
## CreateSamplingSessionResponse Object

### Description
Response object for creating a new sampling session.

### Fields

- **sampling_session_id** (string) - The generated sampling session ID.
```

--------------------------------

### Flexible Loss Functions

Source: https://tinker-docs.thinkingmachines.ai/llms

Provides more flexible (but slower) methods for computing general classes of loss functions.

```APIDOC
## Flexible loss functions: forward_backward_custom

### Description
Provides flexible methods for computing general classes of loss functions, intended for use cases outside of standard cross-entropy or policy gradient.

### Method
Not applicable (Function implementation)

### Endpoint
Not applicable (Function implementation)

### Parameters
Not specified in the provided text.

### Request Example
Not specified in the provided text.

### Response
Not specified in the provided text.
```

--------------------------------

### Manage RL Environment Datasets (`RLDataset`)

Source: https://tinker-docs.thinkingmachines.ai/rl/rl-envs

The `RLDataset` class provides a dataset of `EnvGroupBuilder` instances. Its `get_batch` method allows retrieval of a list of `EnvGroupBuilder` objects, which are then used to create environment groups for training. This modular structure separates data loading from environment logic, offering enhanced control compared to traditional implementations where the dataset is often embedded within the environment itself.

```python
class RLDataset:
    """
    Dataset of EnvGroupBuilders.
    """

    def get_batch(self, index: int) -> list[EnvGroupBuilder]:
        raise NotImplementedError
```

--------------------------------

### Collect On-Policy Rollouts with Asyncio in Python

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Generates rollouts using the policy across parallel environment groups with async execution. It retrieves a batch of environment builders, executes concurrent rollout operations using asyncio.gather, and returns trajectory groups with corresponding logging tags. The function assumes access to a global train_dataset object.

```python
import asyncio
from tinker_cookbook.completers import TokenCompleter
from tinker_cookbook.rl.rollouts import do_group_rollout

async def generate_rollouts(step: int, policy: TokenCompleter):
    # Creates 64 builders, each building 32 MathEnv instances
    env_group_builders_P = train_dataset.get_batch(step)
    # Generate rollouts for each group of 32 environments
    trajectory_groups_P = await asyncio.gather(
        *[do_group_rollout(builder, policy) for builder in env_group_builders_P]
    )
    taglist_P = [builder.logging_tags() for builder in env_group_builders_P]
    return trajectory_groups_P, taglist_P
```

--------------------------------

### LoraConfig Class Definition

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Configuration for LoRA (Low-Rank Adaptation). Specifies the rank and an optional seed for deterministic weight initialization.

```python
class LoraConfig(StrictBase):
    """LoRA rank (dimension of low-rank matrices)"""
    rank: int
    """Seed used for initialization of LoRA weights. Useful if you need deterministic or reproducible initialization of weights."""
    seed: Optional[int] = None
```

--------------------------------

### SaveWeightsForSamplerResponse Model for Weight URIs

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Response model containing Tinker URI paths for model weights saved at specific optimization steps for sampler usage. Includes optional type literal for response discrimination. Enables retrieval of intermediate model checkpoints optimized for sampling operations.

```python
class SaveWeightsForSamplerResponse(BaseModel):
    path: str
    """A tinker URI for model weights for sampling at a specific step"""

    type: Optional[Literal["save_weights_for_sampler"]] = None
```

--------------------------------

### Save Weights For Sampler Request

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Defines the request structure for saving weights for a sampler, specifying the desired path.

```APIDOC
## SaveWeightsForSamplerRequest Objects

```
class SaveWeightsForSamplerRequest(StrictBase)
```

### Description

Represents the request to save weights for a sampler.

### Parameters

#### Request Body

- **path** (string) - Required - A file/directory name for the weights.
```

--------------------------------

### List Available Checkpoints in Python

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Represents the response object for listing available model checkpoints. It contains a list of checkpoints and pagination cursor information.

```python
class CheckpointsListResponse(BaseModel):
    checkpoints: List[Checkpoint]
    cursor: Optional[Any]
```

--------------------------------

### Publish Checkpoint from Tinker Path

Source: https://tinker-docs.thinkingmachines.ai/api-reference/restclient

Publishes a checkpoint referenced by its tinker path, making it publicly accessible. Only the owner of the training run can publish. Returns a Future that completes upon successful publication. Raises HTTPException for various error conditions.

```python
def publish_checkpoint_from_tinker_path(
        tinker_path: str) -> ConcurrentFuture[None]:
    """
    Publish a checkpoint referenced by a tinker path to make it publicly accessible.
    Only the exact owner of the training run can publish checkpoints. Published checkpoints can be unpublished using the unpublish_checkpoint_from_tinker_path method.
    Args:
      * `tinker_path`: The tinker path to the checkpoint (e.g., "tinker://run-id/weights/0001")


    Returns:
      * A `Future` that completes when the checkpoint is published


    Raises: HTTPException: 400 if checkpoint identifier is invalid HTTPException: 404 if checkpoint not found or user doesn't own the training run HTTPException: 409 if checkpoint is already public HTTPException: 500 if there's an error publishing the checkpoint
    """
    pass

# Example:
# future = rest_client.publish_checkpoint_from_tinker_path("tinker://run-id/weights/0001")
# future.result()  # Wait for completion
# print("Checkpoint published successfully")
```

--------------------------------

### POST /save_weights_for_sampler_async

Source: https://tinker-docs.thinkingmachines.ai/api-reference/trainingclient

Asynchronously saves model weights for use with a SamplingClient. This is an asynchronous operation.

```APIDOC
## POST /save_weights_for_sampler_async

### Description
Asynchronously saves model weights for use with a SamplingClient. This is an asynchronous operation.

### Method
POST

### Endpoint
/save_weights_for_sampler_async

### Parameters
#### Request Body
- **name** (str) - Required - The name for the saved sampler weights.

### Response
#### Success Response (200)
- **response** (APIFuture[types.SaveWeightsForSamplerResponse]) - An APIFuture containing the save response with sampler path.

### Request Example
```python
# Save weights asynchronously for inference
try:
    save_future = await training_client.save_weights_for_sampler_async("sampler-001")
    result = await save_future
    print(f"Async sampler weights save initiated. Path: {result.path}")
    # Use the path to create a sampling client
    sampling_client = service_client.create_sampling_client(
        model_path=result.path
    )
except Exception as e:
    print(f"An error occurred during async save for sampler: {e}")
```

### Response Example
```json
{
  "message": "Async sampler weights save initiated."
}
```
```

--------------------------------

### Demonstrate Pipelining Impact on Training Efficiency (Python)

Source: https://tinker-docs.thinkingmachines.ai/clock_cycles.py

This Python script compares the performance of pipelined and non-pipelined training processes. It measures and prints the total time and clock cycles used for both methods, then calculates and displays the percentage improvement achieved by pipelining. Dependencies include the 'asyncio' module for asynchronous operations.

```python
print("CLOCK CYCLES DEMONSTRATION")
print("=" * 70)
print("\nThis script demonstrates the impact of pipelining on training efficiency.")
print("Watch the 'Clock cycles elapsed' to see the difference!")
print(
    "- Pipelined: Should typically use 1 clock cycle per step when server is lightly loaded"
)
print("- Non-pipelined: May use 2+ clock cycles per step (wasting time)\n")

# Run non-pipelined version
non_pipelined_stats = main_non_pipelined()

# Run pipelined version
pipelined_stats = asyncio.run(main_pipelined())

# Show comparison
print("\n" + "=" * 70)
print("PERFORMANCE COMPARISON")
print("=" * 70)
print(
    "\n┌─────────────────────────────┬──────────────┬──────────────┬─────────────┐"
)
print("│ Metric                      │ Non-Pipelined│ Pipelined    │ Improvement │")
print("├─────────────────────────────┼──────────────┼──────────────┼─────────────┤")

np_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_time = non_pipelined_stats["total_time"]
p_
```

--------------------------------

### Calculate LoRA Learning Rate Factor

Source: https://tinker-docs.thinkingmachines.ai/lora-primer

This utility calculates the scaling factor needed to adjust a full fine-tuning learning rate to an equivalent LoRA learning rate. It takes the model name as input and provides a multiplier to ensure appropriate learning rates for LoRA.

```python
from tinker_cookbook.hyperparam_utils import get_lora_lr_over_full_finetune_lr

model_name = "meta-llama/Llama-3.1-8B"
print(get_lora_lr_over_full_finetune_lr(model_name))
```

--------------------------------

### Using Built-in Loss Functions with Tinker API

Source: https://tinker-docs.thinkingmachines.ai/losses

Demonstrates how to use Tinker's `forward_backward_async` method with built-in loss functions like 'importance_sampling' and 'ppo'. It shows the creation of a `Datum` object with necessary input tensors and how to call the method to compute loss and gradients.

```python
import tinker
import torch
from tinker import TensorData

# Create training data with required inputs
datum = tinker.Datum(
    model_input=input_tokens,
    loss_fn_inputs={
        "target_tokens": TensorData.from_torch(torch.tensor(target_tokens)),
        "logprobs": TensorData.from_torch(torch.tensor(sampling_logprobs)),  # Reference logprobs
        "advantages": TensorData.from_torch(torch.tensor(advantages)),
    }
)

# Option 1: Use importance sampling REINFORCE
fwd_bwd_result = await training_client.forward_backward_async(
    [datum], loss_fn="importance_sampling"
)

# Option 2: Use PPO with clipping
fwd_bwd_result = await training_client.forward_backward_async(
    [datum], loss_fn="ppo"
)
```

--------------------------------

### Using `forward_backward` with built-in loss functions

Source: https://tinker-docs.thinkingmachines.ai/losses

Demonstrates how to utilize the `forward_backward` method with predefined loss functions by passing a string identifier. Supports cross-entropy and policy gradient objectives.

```APIDOC
## Using `forward_backward` with Built-in Loss Functions

### Description
This endpoint allows you to use predefined loss functions by specifying them as a string to the `forward_backward` method. It supports common objectives like cross-entropy for supervised learning and policy gradient methods for reinforcement learning.

### Method
`POST` (This is conceptual, as `forward_backward` is a method call within the Tinker library)

### Endpoint
`training_client.forward_backward_async()`

### Parameters
#### Input Tensors (via `datum.loss_fn_inputs`)
- **target_tokens** (`array[(N,), int]`) - Required - Target token IDs for supervised learning.
- **logprobs** (`array[(N,), float]`) - Required (for `cross_entropy`) - Log probabilities of predicted tokens.
- **target_logprobs** (`array[(N,), float]`) - Required (for policy gradient losses) - Log probabilities from the learner policy.
- **sampling_logprobs** (`array[(N,), float]`) - Required (for `importance_sampling` and `ppo`) - Log probabilities from the sampler policy.
- **advantages** (`array[(N,), float]`) - Required (for policy gradient losses) - Advantages for reinforcement learning.

#### Loss Function Identifier
- **loss_fn** (`string`) - Required - The identifier for the desired loss function. Supported values include: `"cross_entropy"`, `"importance_sampling"`, `"ppo"`.

### Request Example
```python
import tinker
import torch
from tinker import TensorData

# Assume input_tokens, target_tokens, sampling_logprobs, advantages are defined

# Create training data with required inputs
datum = tinker.Datum(
    model_input=input_tokens,
    loss_fn_inputs={
        "target_tokens": TensorData.from_torch(torch.tensor(target_tokens)),
        "sampling_logprobs": TensorData.from_torch(torch.tensor(sampling_logprobs)),  # Reference logprobs
        "advantages": TensorData.from_torch(torch.tensor(advantages)),
    }
)

# Option 1: Use importance sampling REINFORCE
fwd_bwd_result = await training_client.forward_backward_async(
    [datum], loss_fn="importance_sampling"
)

# Option 2: Use PPO with clipping
fwd_bwd_result = await training_client.forward_backward_async(
    [datum], loss_fn="ppo"
)

# Option 3: Use cross-entropy for supervised learning
# Requires target_logprobs and potentially weights
fwd_bwd_result = await training_client.forward_backward_async(
    [datum], loss_fn="cross_entropy"
)
```

### Response
#### Success Response (`ForwardBackwardOutput`)
- **loss_fn_outputs** (`dict`) - A dictionary containing output tensors from the loss function.
  - **loss** (`scalar`) - The computed loss value.
  - **logprobs** (`array[(N,), float]`) - Log probabilities of predicted tokens (relevant for supervised learning).
  - Other diagnostics specific to the loss function.

#### Response Example
```json
{
  "loss_fn_outputs": {
    "loss": 0.543,
    "logprobs": [0.1, 0.2, 0.3, 0.4]
  }
}
```
```

--------------------------------

### OptimStepResponse Object

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Contains metrics resulting from an optimization step.

```APIDOC
## OptimStepResponse Object

### Description
Metrics from an optimization step.

### Fields
- **metrics** (dict) - Key-value pairs of optimization step metrics.
```

--------------------------------

### Create LLM-as-a-Judge Evaluation Task

Source: https://tinker-docs.thinkingmachines.ai/evals

This Python script demonstrates how to create a custom evaluation task using Inspect AI, specifically for an LLM-as-a-judge scenario. It defines a QA dataset, sets up a sampling client from Tinker, and configures an InspectAIModel to act as the grader. The task uses model-graded QA scoring with specified instructions.

```python
import tinker
from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import GenerateConfig as InspectAIGenerateConfig
from inspect_ai.model import Model as InspectAIModel
from inspect_ai.scorer import model_graded_qa
from inspect_ai.solver import generate
from tinker_cookbook.eval.inspect_utils import InspectAPIFromTinkerSampling

QA_DATASET = MemoryDataset(
    name="qa_dataset",
    samples=[
        Sample(
            input="What is the capital of France?",
            target="Paris",
        ),
        Sample(
            input="What is the capital of Italy?",
            target="Rome",
        ),
    ],
)

service_client = tinker.ServiceClient()
sampling_client = service_client.create_sampling_client(
    base_model="meta-llama/Llama-3.1-8B-Instruct"
)

api = InspectAPIFromTinkerSampling(
    renderer_name="llama3", 
    model_name="meta-llama/Llama-3.1-8B-Instruct",
    sampling_client=sampling_client,
    verbose=False,
)

GRADER_MODEL = InspectAIModel(api=api, config=InspectAIGenerateConfig())


@task
def example_lm_as_judge() -> Task:
    """
    Example task using LLM-as-a-judge scoring.

    Note: The grader model defaults to the model being evaluated.
    To use a different grader model, specify it with --model-grader when using inspect directly.
    """
    return Task(
        name="llm_as_judge",
        dataset=QA_DATASET,
        solver=generate(),
        scorer=model_graded_qa(
            instructions="Grade strictly against the target text as general answer key and rubric. "
            "Respond 'GRADE: C' if correct or 'GRADE: I' otherwise.",
            partial_credit=False,
            # model parameter is optional - if not specified, uses the model being evaluated
            model=GRADER_MODEL,
        ),
    )

```

--------------------------------

### Asynchronously Optimize Model Parameters with Adam Optimizer

Source: https://tinker-docs.thinkingmachines.ai/api-reference/trainingclient

Provides an asynchronous version of the `optim_step` function. It updates model parameters using the Adam optimizer, accepting similar parameters. This is useful for non-blocking operations within an async environment.

```python
async def optim_step_async(
        adam_params: types.AdamParams) -> APIFuture[types.OptimStepResponse]:
    """
    Async version of optim_step.
    """
    pass
```

--------------------------------

### Evaluate DPO Models (Bash)

Source: https://tinker-docs.thinkingmachines.ai/llms-full

This command evaluates a trained DPO model using the inspect evaluation framework. It requires specifying the model path, base model name, tasks for evaluation (e.g., 'ifeval', 'paws'), and the renderer name for formatting conversations.

```bash
MODEL_PATH=tinker://YOUR_MODEL_PATH_HERE
python -m tinker_cookbook.run_inspect_evals \
    model_path=$MODEL_PATH \
    model_name=meta-llama/Llama-3.2-1B \
    tasks=ifeval,paws \
    renderer_name=role_colon
```

--------------------------------

### REST Client Creation

Source: https://tinker-docs.thinkingmachines.ai/api-reference/serviceclient

Creates a synchronous client for interacting with REST API endpoints. This client allows for querying model information, checkpoints, sessions, and managing checkpoint visibility.

```APIDOC
## create_rest_client

### Description
Create a RestClient for REST API operations. The RestClient provides access to various REST endpoints for querying model information, checkpoints, sessions, and managing checkpoint visibility.

### Method
FUNCTION

### Endpoint
N/A (Client Initialization)

### Parameters
#### Path Parameters
None

#### Query Parameters
None

#### Request Body
None

### Request Example
```python
rest_client = service_client.create_rest_client()

# List checkpoints for a training run
checkpoints = rest_client.list_checkpoints("run-id").result()

# Get training run info
training_run = rest_client.get_training_run("run-id").result()

# Publish a checkpoint
rest_client.publish_checkpoint_from_tinker_path(
    "tinker://run-id/weights/checkpoint-001"
).result()
```

### Response
#### Success Response
- **RestClient** (object) - A RestClient instance for accessing REST API endpoints.

#### Response Example
```json
{
  "message": "RestClient created successfully"
}
```
```

--------------------------------

### Create Rest Client

Source: https://tinker-docs.thinkingmachines.ai/api-reference/serviceclient

Creates a RestClient for interacting with the Tinker API through RESTful operations, such as listing available weights or model information.

```APIDOC
## Create Rest Client

### Description
Creates a `RestClient` instance for performing REST API operations, such as listing weights or querying model details.

### Method
`create_rest_client`

### Endpoint
N/A (Client-side method)

### Parameters
This method takes no parameters.

### Request Example
```python
rest_client = service_client.create_rest_client()
# Use rest_client to interact with REST endpoints
```

### Response
#### Success Response (200)
- **RestClient** (object) - A `RestClient` instance configured for REST API operations.
```

--------------------------------

### TelemetryBatch Object

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Structure for batching telemetry data.

```APIDOC
## TelemetryBatch Object

### Description
Represents a batch of telemetry data.

### Fields

- **platform** (string) - Host platform name.
- **sdk_version** (string) - SDK version string.
```

--------------------------------

### POST /optim_step_async

Source: https://tinker-docs.thinkingmachines.ai/api-reference/trainingclient

Asynchronously updates model parameters using the Adam optimizer. This is an asynchronous operation.

```APIDOC
## POST /optim_step_async

### Description
Asynchronously updates model parameters using the Adam optimizer. This is an asynchronous operation.

### Method
POST

### Endpoint
/optim_step_async

### Parameters
#### Request Body
- **adam_params** (types.AdamParams) - Required - Adam optimizer parameters (learning_rate, betas, eps, weight_decay)

### Response
#### Success Response (200)
- **response** (APIFuture[types.OptimStepResponse]) - An APIFuture containing the optimizer step response

### Request Example
```python
# This is an async function, so you would await its completion
try:
    optim_future = await training_client.optim_step_async(
        types.AdamParams(
            learning_rate=1e-4,
            weight_decay=0.01
        )
    )
    optim_result = await optim_future
    print("Async optimizer step completed.")
except Exception as e:
    print(f"An error occurred: {e}")
```

### Response Example
```json
{
  "message": "Async optimizer step initiated."
}
```
```

--------------------------------

### Save Checkpoint for Sampling with Tinker

Source: https://tinker-docs.thinkingmachines.ai/save-load

Saves a copy of model weights suitable for sampling and returns the path. It's faster and requires less storage than saving the full state. Useful for testing model performance.

```python
import tinker
service_client = tinker.ServiceClient()
training_client = service_client.create_lora_training_client(
    base_model="meta-llama/Llama-3.2-1B", rank=32
)

sampling_path = training_client.save_weights_for_sampler(name="0000").result().path
sampling_client = service_client.create_sampling_client(model_path=sampling_path)
```

--------------------------------

### SupportedModel Wrapper for Model Names

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Minimal Pydantic model wrapper for specifying supported model names through an optional string field. Provides basic model identification capability for configuration and validation scenarios. Enables optional model name specification throughout the framework.

```python
class SupportedModel(BaseModel):
    model_name: Optional[str] = None
```

--------------------------------

### ModelInput Class for Token Sequence Management

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Defines a strict base model for handling sequences of input chunks with methods for token conversion, length calculation, and immutable appending operations. Supports creation from integer token lists and requires all chunks to be EncodedTextChunk instances for token conversion. Provides functional-style operations that return new ModelInput instances.

```python
class ModelInput(StrictBase):
    chunks: List[ModelInputChunk]
    """Sequence of input chunks (formerly TokenSequence)"""


    @classmethod
    def from_ints(cls, tokens: List[int]) -> "ModelInput":
        """
        Create a ModelInput from a list of ints (tokens).
        """
        return cls(chunks=[EncodedTextChunk(tokens=tokens)])

    def to_ints(self) -> List[int]:
        """
        Convert the ModelInput to a list of ints (tokens)
        Throws exception if there are any non-token chunks
        """
        if not all(isinstance(chunk, EncodedTextChunk) for chunk in self.chunks):
            raise ValueError(f"to_ints only supported for ModelInput with EncodedTextChunks, got {[type(chunk) for chunk in self.chunks]}")
        return [token for chunk in self.chunks for token in chunk.tokens]

    @property
    def length(self) -> int:
        """
        Return the total context length used by this ModelInput.
        """
        return sum(chunk.length for chunk in self.chunks)

    @classmethod
    def empty(cls) -> "ModelInput":
        """
        Create an empty ModelInput.
        """
        return cls(chunks=[])

    def append(self, chunk: ModelInputChunk) -> "ModelInput":
        """
        Add a new chunk, return a new ModelInput.
        """
        return ModelInput(chunks=self.chunks + [chunk])

    def append_int(self, token: int) -> "ModelInput":
        """
        Add a new token, return a new ModelInput.
        """
        return self.append(EncodedTextChunk(tokens=[token]))
```

--------------------------------

### Optimize Model Parameters with Adam Optimizer

Source: https://tinker-docs.thinkingmachines.ai/api-reference/trainingclient

Updates model parameters using the Adam optimizer. It accepts Adam optimizer parameters like learning rate, betas, epsilon, and weight decay. Returns an APIFuture that resolves with the optimizer step response. This function is synchronous.

```python
def optim_step(
        adam_params: types.AdamParams) -> APIFuture[types.OptimStepResponse]:
    """
    Update model parameters using Adam optimizer.
    Args:
      * `adam_params`: Adam optimizer parameters (learning_rate, betas, eps, weight_decay)


    Returns:
      * `APIFuture` containing optimizer step response
    """
    pass
```

--------------------------------

### Build Groups of RL Environments (`EnvGroupBuilder`)

Source: https://tinker-docs.thinkingmachines.ai/rl/rl-envs

The `EnvGroupBuilder` class is responsible for creating a group of RL environments. This is crucial for scenarios like multi-agent training or comparing multiple samples within a single training objective. Typically, it instantiates multiple copies of the same environment, providing a collection of environments for the training loop.

```python
class EnvGroupBuilder:
    """
    Builds a group of environments.
    """

    async def make_envs(self) -> Sequence[Env]:
        raise NotImplementedError
```

--------------------------------

### ImageAssetPointerChunk Object

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Represents a pointer to an image asset, including its format, dimensions, and token count.

```APIDOC
## ImageAssetPointerChunk Object

### Description
Pointer to an image asset.

### Fields
- **format** (str) - Image format.
- **height** (int) - Image height in pixels.
- **location** (str) - Path or URL to the image asset.
- **tokens** (int) - Number of tokens this image represents.
- **width** (int) - Image width in pixels.
```

--------------------------------

### Load Model Weights from a Saved Checkpoint

Source: https://tinker-docs.thinkingmachines.ai/api-reference/trainingclient

Loads model weights from a previously saved checkpoint specified by its Tinker path. It returns an APIFuture that resolves with the load response. This function is synchronous.

```python
def load_state(path: str) -> APIFuture[types.LoadWeightsResponse]:
    """
    Load model weights from a saved checkpoint.
    Args:
      * `path`: Tinker path to saved weights (e.g., "tinker://run-id/weights/checkpoint-001")


    Returns:
      * `APIFuture` containing the load response
    """
    pass
```

--------------------------------

### TokenCompleter Interface

Source: https://tinker-docs.thinkingmachines.ai/completers

Details the TokenCompleter interface, its parameters, and return types. This completer operates on tokens and is used by RL algorithms.

```APIDOC
## TokenCompleter Interface

### Description
The `TokenCompleter` interface is the foundational component used by Reinforcement Learning (RL) algorithms as they operate directly on tokens during training.

### Method
`__call__`

### Endpoint
N/A (Interface definition)

### Parameters
#### Path Parameters
None

#### Query Parameters
None

#### Request Body
- **model_input** (types.ModelInput) - Required - The input provided to the model.
- **stop** (StopCondition) - Required - Conditions to stop generation, defined by stop strings or token IDs.
```

--------------------------------

### Python LoraConfig Class for LoRA Configuration

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Configuration for Low-Rank Adaptation (LoRA), specifying the rank, seed for initialization, and which layers (unembedding, MLP, attention) to train.

```python
class LoraConfig(StrictBase):
    rank: int
    """LoRA rank (dimension of low-rank matrices)"""

    seed: Optional[int] = None
    """Seed used for initialization of LoRA weights.

    Useful if you need deterministic or reproducible initialization of weights.
    """

    train_unembed: bool = True
    """Whether to add lora to the unembedding layer"""

    train_mlp: bool = True
    """Whether to add loras to the MLP layers (including MoE layers)"""

    train_attn: bool = True
    """Whether to add loras to the attention layers"""
```

--------------------------------

### Saving Weights for Sampling

Source: https://tinker-docs.thinkingmachines.ai/save-load

Saves a copy of the model weights that can be used for sampling. This method is faster and requires less storage than saving the full training state.

```APIDOC
## POST /save_weights_for_sampler

### Description
Saves a copy of the model weights for sampling purposes.

### Method
POST

### Endpoint
`/save_weights_for_sampler`

### Parameters
#### Query Parameters
- **name** (string) - Required - A string to identify the checkpoint (e.g., "0000", "step_1000").

### Request Example
```json
{
  "name": "0000"
}
```

### Response
#### Success Response (200)
- **path** (string) - The fully-qualified path to the saved checkpoint (e.g., "tinker://<model_id>/<name>").

#### Response Example
```json
{
  "path": "tinker://my-model-id/0000"
}
```
```

--------------------------------

### List User Checkpoints

Source: https://tinker-docs.thinkingmachines.ai/api-reference/restclient

Lists all checkpoints for the currently authenticated user across all their training runs. Supports pagination with 'limit' and 'offset' parameters. Returns a Future containing a CheckpointsListResponse with checkpoints and cursor information. The checkpoints are sorted by time, with the newest first.

```python
def list_user_checkpoints(
        limit: int = 100,
        offset: int = 0) -> ConcurrentFuture[types.CheckpointsListResponse]

# Example Usage:
future = rest_client.list_user_checkpoints(limit=50)
response = future.result()
print(f"Found {len(response.checkpoints)} checkpoints")
print(f"Total: {response.cursor.total_count if response.cursor else 'Unknown'}")
for checkpoint in response.checkpoints:
    print(f"  {checkpoint.training_run_id}/{checkpoint.checkpoint_id}")
# Get next page if there are more checkpoints
if response.cursor and response.cursor.offset + response.cursor.limit < response.cursor.total_count:
    next_page = rest_client.list_user_checkpoints(limit=50, offset=50)
```

```python
async def list_user_checkpoints_async(limit: int = 100,
                                      offset: int = 0
                                      ) -> types.CheckpointsListResponse
```

--------------------------------

### Sync and Async API Methods

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Tinker's Python library provides both synchronous and asynchronous versions for most methods. Asynchronous methods are indicated by an `_async` suffix.

```APIDOC
## Sync and Async API Methods

Every method in the Tinker Python library has both a synchronous (sync) and an asynchronous (async) version. The async variants end with `_async`:

| **Client**        | **Sync method**              | **Async method**                   |
|-------------------|------------------------------|------------------------------------|
| `ServiceClient` | `create_lora_training_client()`  | `create_lora_training_client_async()`|
| `TrainingClient`| `forward()`                  | `forward_async()`                  |
| `SamplingClient`| `sample()`                   | `sample_async()`                   |
| `RestClient`      | `list_training_run_ids()`    | `list_training_run_ids_async()`    |

Tinker's `async` functionality requires an `asyncio` event loop, which you typically run like `asyncio.run(main())`.

**When to use each:**

- **Async:** Best for high-performance workflows where you need concurrency, especially when waiting on multiple network calls.
- **Sync:** Simpler for scripts and learning examples. Easier to reason about but blocks on each operation.
```

--------------------------------

### Forward Backward Implementation

Source: https://tinker-docs.thinkingmachines.ai/llms

Implements gradient accumulation on a minibatch of data using the Tinker API. The function accepts a training client and a batch of data, then performs asynchronous forward-backward passes with a specified loss function. Returns training log probabilities for each data point in the batch.

```python
async def forward_backward(
    training_client: tinker.TrainingClient,
    batch_d: List[tinker.Datum],
) -> List[torch.Tensor]:
    """Accumulate gradients on a minibatch of data"""
    fwd_bwd_future = await training_client.forward_backward_async(
        list(map(remove_mask, batch_d)), loss_fn="importance_sampling"
    )
    fwd_bwd_result = await fwd_bwd_future.result_async()

    # Extract training logprobs from loss_fn_outputs
    training_logprobs_D: list[torch.Tensor] = []
    for output in fwd_bwd_result.loss_fn_outputs:
        training_logprobs = output["logprobs"].to_torch()
        training_logprobs_D.append(training_logprobs)

    return training_logprobs_D
```

--------------------------------

### Mathematical Formulation of Surrogate Loss (Python)

Source: https://tinker-docs.thinkingmachines.ai/losses

Illustrates the mathematical concept behind Tinker's `forward_backward_custom` by showing the construction of a surrogate loss function that is linear in log probabilities but shares the same gradient as the original nonlinear loss. This is a key internal mechanism for efficient gradient computation without pickling user functions.

```python
logprobs = compute_target_logprobs(params)
surrogate_loss = (logprobs * logprob_grads).sum()
# where logprob_grads = dLoss/dLogprobs
```

--------------------------------

### Compute Forward/Backward Pass with Custom Loss in Python

Source: https://tinker-docs.thinkingmachines.ai/api-reference/trainingclient

Explains how to compute forward and backward passes using a custom loss function. This allows for more flexibility in defining the loss calculation and gradient computation, returning an APIFuture with custom loss results.

```python
def custom_loss(data, logprobs_list):
    # Custom loss computation
    loss = torch.mean(torch.stack([torch.mean(lp) for lp in logprobs_list]))
    metrics = {"custom_metric": loss.item()}
    return loss, metrics

future = training_client.forward_backward_custom(data, custom_loss)
result = future.result()
print(f"Custom loss: {result.loss}")
print(f"Metrics: {result.metrics}")
```

--------------------------------

### Python ImageAssetPointerChunk Class

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Represents a pointer to an image asset, including its format, dimensions, location, and token count. Provides a 'length' property derived from the token count.

```python
class ImageAssetPointerChunk(StrictBase):
    format: Literal["png", "jpeg"]
    """Image format"""

    height: int
    """Image height in pixels"""

    location: str
    """Path or URL to the image asset"""

    tokens: int
    """Number of tokens this image represents"""

    width: int
    """Image width in pixels"""

    type: Literal["image_asset_pointer"] = "image_asset_pointer"

    @property
    def length(self) -> int:
        return self.tokens
```

--------------------------------

### CreateSamplingSessionRequest Object Definition (Python)

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Defines the parameters required to create a new sampling session. It includes session identifiers, and optional base model and model path information for specifying the model to sample from.

```python
class CreateSamplingSessionRequest(StrictBase):
    session_id: str
    sampling_session_seq_id: int
    base_model: Optional[str] = None
    model_path: Optional[str] = None
```

--------------------------------

### Specify Model Weights Loading in Python

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Defines the request object for loading model weights. It specifies the Tinker URI for the weights and an option to include optimizer state.

```python
class LoadWeightsRequest(StrictBase):
    path: str
    optimizer: bool = False
```

--------------------------------

### Run Offline Evaluations with Inspect AI

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Executes standard evaluations using the Inspect AI library. This script evaluates models using Tinker's internal sampling functionality for specified tasks.

```bash
MODEL_PATH=tinker://FIXME # YOUR MODEL PATH HERE
python -m tinker_cookbook.eval.run_inspect_evals \
    model_path=$MODEL_PATH \
    model_name=MODEL_NAME # YOUR MODEL_NAME HERE \
    tasks=inspect_evals/ifeval,inspect_evals/mmlu_0_shot \
    renderer_name=RENDERER_NAME # YOUR RENDERER_NAME HERE
```

--------------------------------

### SampleResponse Class Definition

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Represents the response from a sampling request. It can include log probabilities for prompt tokens if requested, providing insights into token likelihood.

```python
class SampleResponse(BaseModel):
    """If prompt_logprobs was set to true in the request, logprobs are computed for every token in the prompt. The `prompt_logprobs` response contains a float32 value for every token in the prompt."""
    prompt_logprobs: Optional[List[float]] = None
    """If topk_prompt_logprobs was set to a positive integer k in the request, the top-k logprobs are computed for every token in the prompt. The `topk_prompt_logprobs` response contains, for every token in the prompt, a list of up to k (token_id, logprob) tuples."""
    topk_prompt_logprobs: Optional[List[List[Tuple[int, float]]]] = None
```

--------------------------------

### SamplingParams Objects

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Defines the parameters for sampling, including max tokens, seed, stop sequences, temperature, top_k, and top_p.

```APIDOC
## SamplingParams Objects

```
class SamplingParams(BaseModel)
```

### Description

Parameters that control the sampling process.

### Parameters

#### Request Body

- **max_tokens** (integer) - Optional - Maximum number of tokens to generate.
- **seed** (integer) - Optional - Random seed for reproducible generation.
- **stop** (array of strings) - Optional - Stop sequences for generation.
- **temperature** (number) - Optional - Sampling temperature.
- **top_k** (integer) - Optional - Top-k sampling parameter (-1 for no limit).
- **top_p** (number) - Optional - Nucleus sampling probability.
```

--------------------------------

### Retrieve Checkpoint Archive URL in Python

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Represents the response containing a signed URL to download a checkpoint archive. It also includes the expiration timestamp for the URL, if available.

```python
class CheckpointArchiveUrlResponse(BaseModel):
    url: str
    expires: Optional[int]
```

--------------------------------

### List Sessions

Source: https://tinker-docs.thinkingmachines.ai/api-reference/restclient

Lists available sessions with support for pagination. Allows fetching sessions in batches using 'limit' and 'offset' parameters. Returns a Future containing a ListSessionsResponse, which includes a list of session IDs. This function is essential for browsing and managing multiple sessions.

```python
def list_sessions(
        limit: int = 20,
        offset: int = 0) -> ConcurrentFuture[types.ListSessionsResponse]

# Example Usage:
future = rest_client.list_sessions(limit=50)
response = future.result()
print(f"Found {len(response.sessions)} sessions")
# Get next page
next_page = rest_client.list_sessions(limit=50, offset=50)
```

```python
async def list_sessions_async(limit: int = 20,
                              offset: int = 0) -> types.ListSessionsResponse
```

--------------------------------

### ForwardBackwardOutput Object

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Details the structure of the `ForwardBackwardOutput` object, used in training processes.

```APIDOC
## ForwardBackwardOutput Object

### Description
Represents the output of a forward-backward pass during training.

### Fields

- **loss_fn_output_type** (string) - The type of the ForwardBackward output. Possible values include [...] (TODO).
- **loss_fn_outputs** (object) - A dictionary mapping field names to tensor data.
- **metrics** (object) - Training metrics as key-value pairs.
```

--------------------------------

### Save Weights For Sampler Response (Internal)

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Internal response structure for saving weights, including the tinker URI path and sampling session ID.

```APIDOC
## SaveWeightsForSamplerResponseInternal Objects

```
class SaveWeightsForSamplerResponseInternal(BaseModel)
```

### Description

Internal response structure after saving weights for a sampler.

### Response (200)

- **path** (string) - A tinker URI for model weights for sampling at a specific step.
- **sampling_session_id** (string) - The generated sampling session ID.
```

--------------------------------

### Supervised Learning: Cross-Entropy Loss

Source: https://tinker-docs.thinkingmachines.ai/llms

Implements the standard cross-entropy loss for supervised learning to optimize the policy by maximizing the log-probability of tokens.

```APIDOC
## Supervised Learning: cross_entropy

### Description
Optimizes the policy $p_\theta$ to maximize the log-probability of the tokens $x$ using the standard cross-entropy loss.

### Method
Not applicable (Function implementation)

### Endpoint
Not applicable (Function implementation)

### Parameters
#### Input tensors
- **target_tokens** (array[(N,), int]) - Target token IDs
- **weights** (array[(N,), float]) - Token-level loss weights (typically from the renderer)

#### Output tensors
- **logprobs** (array[(N,), float]) - Log probabilities of predicted tokens

#### Output diagnostics
- **loss:sum** (scalar) - Sum of weighted cross-entropy losses

### Request Example
```json
{
  "target_tokens": [1, 2, 3],
  "weights": [1.0, 1.0, 0.5]
}
```

### Response
#### Success Response (200)
- **logprobs** (array[(N,), float]) - Log probabilities of predicted tokens
- **loss:sum** (scalar) - Sum of weighted cross-entropy losses

#### Response Example
```json
{
  "logprobs": [-0.1, -0.5, -0.3],
  "loss:sum": 1.95
}
```
```

--------------------------------

### Pipelined Training Loop

Source: https://tinker-docs.thinkingmachines.ai/clock_cycles.py

Implements a pipelined training loop where the next batch is submitted before the current one finishes. This maximizes clock cycle utilization by ensuring a continuous queue of requests. Requires 'asyncio', 'tinker', and 'numpy'.

```python
import asyncio
import tinker
from tinker import types
import numpy as np

async def main_pipelined():
    """
    Pipelined training loop: Submit the next batch before waiting for the current batch.

    This approach maximizes clock cycle utilization by ensuring there's always a request
    queued when a new cycle starts.
    """
    print("\n" + "=" * 70)
    print("RUNNING PIPELINED TRAINING")
    print("=" * 70)
    print(
        "In this version, we submit the next batch before waiting for the current one."
    )
    print("This ensures we don't miss any clock cycles.\n")

    service_client = tinker.ServiceClient()
```

--------------------------------

### Save Model Weights for Sampling Client

Source: https://tinker-docs.thinkingmachines.ai/api-reference/trainingclient

Saves model weights specifically for use with a SamplingClient. This allows for efficient extraction of weights for inference purposes. The function returns an APIFuture containing the save response, including the path to the saved sampler weights. This is a synchronous operation.

```python
def save_weights_for_sampler(
        name: str) -> APIFuture[types.SaveWeightsForSamplerResponse]:
    """
    Save model weights for use with a SamplingClient.
    Args:
      * `name`: Name for the saved sampler weights


    Returns:
      * `APIFuture` containing the save response with sampler path
    """
    pass
```

--------------------------------

### POST /save_weights_for_sampler

Source: https://tinker-docs.thinkingmachines.ai/api-reference/trainingclient

Saves model weights specifically for use with a SamplingClient. This is a synchronous operation.

```APIDOC
## POST /save_weights_for_sampler

### Description
Saves model weights specifically for use with a SamplingClient. This is a synchronous operation.

### Method
POST

### Endpoint
/save_weights_for_sampler

### Parameters
#### Request Body
- **name** (str) - Required - The name for the saved sampler weights.

### Response
#### Success Response (200)
- **response** (types.SaveWeightsForSamplerResponse) - The save response containing the sampler path.

### Request Example
```python
# Save weights for inference
save_future = training_client.save_weights_for_sampler("sampler-001")
result = await save_future
print(f"Sampler weights saved to: {result.path}")
 
# Use the path to create a sampling client
sampling_client = service_client.create_sampling_client(
    model_path=result.path
)
```

### Response Example
```json
{
  "path": "tinker://runs/run-id/sampler_weights/sampler-001"
}
```
```

--------------------------------

### POST /save_state

Source: https://tinker-docs.thinkingmachines.ai/api-reference/trainingclient

Saves the current model weights to persistent storage. This is a synchronous operation.

```APIDOC
## POST /save_state

### Description
Saves the current model weights to persistent storage. This is a synchronous operation.

### Method
POST

### Endpoint
/save_state

### Parameters
#### Request Body
- **name** (str) - Required - The name for the saved checkpoint.

### Response
#### Success Response (200)
- **response** (types.SaveWeightsResponse) - The save response containing the checkpoint path.

### Request Example
```python
# Save after training
save_future = training_client.save_state("checkpoint-001")
result = await save_future
print(f"Saved to: {result.path}")
```

### Response Example
```json
{
  "path": "tinker://runs/run-id/weights/checkpoint-001"
}
```
```

--------------------------------

### POST /save_state_async

Source: https://tinker-docs.thinkingmachines.ai/api-reference/trainingclient

Asynchronously saves the current model weights to persistent storage. This is an asynchronous operation.

```APIDOC
## POST /save_state_async

### Description
Asynchronously saves the current model weights to persistent storage. This is an asynchronous operation.

### Method
POST

### Endpoint
/save_state_async

### Parameters
#### Request Body
- **name** (str) - Required - The name for the saved checkpoint.

### Response
#### Success Response (200)
- **response** (APIFuture[types.SaveWeightsResponse]) - An APIFuture containing the save response with checkpoint path.

### Request Example
```python
# Save after training asynchronously
try:
    save_future = await training_client.save_state_async("checkpoint-001")
    result = await save_future
    print(f"Async save initiated. Path: {result.path}")
except Exception as e:
    print(f"An error occurred during async save: {e}")
```

### Response Example
```json
{
  "message": "Async save initiated."
}
```
```

--------------------------------

### Save and Load Full Training State with Tinker

Source: https://tinker-docs.thinkingmachines.ai/save-load

Saves both model weights and the optimizer state, allowing for full resumption of training. This method is crucial for multi-step pipelines, hyperparameter adjustments, or recovery from interruptions.

```python
resume_path = training_client.save_state(name="0010").result().path
training_client.load_state(resume_path)
```

--------------------------------

### Load Weights Response

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Response structure for loading weights, providing the tinker URI path to the loaded weights.

```APIDOC
## LoadWeightsResponse Objects

```
class LoadWeightsResponse(BaseModel)
```

### Description

Response structure after loading weights.

### Response (200)

- **path** (string) - A tinker URI for model weights at a specific step.
```

--------------------------------

### TokenCompleter Return Type

Source: https://tinker-docs.thinkingmachines.ai/completers

Describes the `TokensWithLogprobs` object returned by the `TokenCompleter`.

```APIDOC
### Response
#### Success Response (200)
- **tokens** (list[str] or list[int]) - The sequence of generated tokens.
- **maybe_logprobs** (Optional[list[float]]) - Optional log probabilities for each generated token.
```

--------------------------------

### Collect Sweep Results from Metrics Files

Source: https://tinker-docs.thinkingmachines.ai/supervised-learning/sweep-case-study

Reads and aggregates results from multiple experiment runs by parsing `metrics.jsonl` and `config.json` files. It extracts the learning rate and final loss for each completed experiment.

```python
from glob import glob
import pandas
import os
import json

data = []
for fname in sorted(glob(os.path.expanduser("/tmp/sft-lr-sweep/*/metrics.jsonl"))):
    df = pandas.read_json(fname, lines=True)
    # make sure the experiment is completed
    if len(df) == 0 or df["progress"].iloc[-1] < 0.98:
        continue
    config_fname = fname.replace("metrics.jsonl", "config.json")
    with open(config_fname, "rb") as f:
        metadata = json.load(f)
    data.append({
        "fname": fname,
        "learning_rate": metadata["learning_rate"],
        "final_loss": df["train_mean_nll"].iloc[-1].item()
    })

print(f"Read metrics for {len(data)} experiments")
```

--------------------------------

### AdamParams Object

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Defines the parameters for the Adam optimizer, including learning rate and coefficients for moving averages.

```APIDOC
## AdamParams Object

### Description
Learning rate and coefficients for the Adam optimizer.

### Fields
- **learning_rate** (float) - The learning rate for the optimizer.
- **beta1** (float) - Coefficient for computing running averages of gradient.
- **beta2** (float) - Coefficient for computing running averages of gradient square.
- **eps** (float) - Term added to the denominator for numerical stability.
```

--------------------------------

### ForwardBackwardInput Object

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Input data for a forward/backward pass, including data, loss function, and configuration.

```APIDOC
## ForwardBackwardInput Object

### Description
Input data for a forward/backward pass.

### Fields
- **data** (list) - Array of input data for the forward/backward pass.
- **loss_fn** (str) - Fully qualified function path for the loss function.
- **loss_fn_config** (dict, optional) - Optional configuration parameters for the loss function (e.g., PPO clip thresholds, DPO beta).
```

--------------------------------

### Create REST Client (Python)

Source: https://tinker-docs.thinkingmachines.ai/api-reference/serviceclient

Creates a RestClient for interacting with REST API endpoints. This client is used for operations like querying model information, checkpoints, sessions, and managing checkpoint visibility. It returns a RestClient object.

```python
def create_rest_client() -> RestClient
```

```python
rest_client = service_client.create_rest_client()

# List checkpoints for a training run
checkpoints = rest_client.list_checkpoints("run-id").result()

# Get training run info
training_run = rest_client.get_training_run("run-id").result()

# Publish a checkpoint
rest_client.publish_checkpoint_from_tinker_path(
    "tinker://run-id/weights/checkpoint-001"
).result()
```

--------------------------------

### Represent Checkpoint Information in Python

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Defines the structure for minimal information required to load public checkpoints. It includes details like checkpoint ID, type, timestamp, Tinker path, size, and public accessibility.

```python
class Checkpoint(BaseModel):
    checkpoint_id: str
    checkpoint_type: str
    time: datetime
    tinker_path: str
    size_bytes: int
    public: bool
```

--------------------------------

### SaveWeightsResponse Model for Model Weight Paths

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Response model providing Tinker URI paths for model weights saved during training at specific steps. Similar to SaveWeightsForSamplerResponse but for general weight persistence use cases. Supports optional type discrimination and provides stable references to model checkpoints.

```python
class SaveWeightsResponse(BaseModel):
    path: str
    """A tinker URI for model weights at a specific step"""

    type: Optional[Literal["save_weights"]] = None
```

--------------------------------

### Asynchronously Save Model Weights for Sampling Client

Source: https://tinker-docs.thinkingmachines.ai/api-reference/trainingclient

An asynchronous version of `save_weights_for_sampler`. It saves model weights for a SamplingClient in a non-blocking manner, returning an APIFuture with the save details. This is beneficial for maintaining responsiveness in applications that require frequent weight saving for sampling.

```python
async def save_weights_for_sampler_async(
        name: str) -> APIFuture[types.SaveWeightsForSamplerResponse]:
    """
    Async version of save_weights_for_sampler.
    """
    pass
```

--------------------------------

### TelemetryBatch Class Definition

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

A batch of telemetry data. Includes the platform host name and the SDK version used.

```python
class TelemetryBatch(BaseModel):
    """Host platform name"""
    platform: str
    """SDK version string"""
    sdk_version: str
```

--------------------------------

### Calculate LoRA Parameter Count

Source: https://tinker-docs.thinkingmachines.ai/lora-primer

This utility calculates the number of parameters involved in LoRA adaptation for a given model and LoRA rank. It is useful for determining if the LoRA parameter count is sufficient for tasks like supervised learning on large datasets.

```python
from tinker_cookbook.hyperparam_utils import get_lora_param_count

model_name = "meta-llama/Llama-3.1-8B"
print(get_lora_param_count(model_name, lora_rank=32))
```

--------------------------------

### Cursor Object for Pagination

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Details the `Cursor` object used for paginating results.

```APIDOC
## Cursor Object

### Description
An object used for handling pagination of results.

### Fields

- **offset** (integer) - The offset used for pagination.
- **limit** (integer) - The maximum number of items requested.
- **total_count** (integer) - The total number of items available.
```

--------------------------------

### Save Weights For Sampler Response

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Response structure after saving weights, providing the tinker URI path for the saved weights.

```APIDOC
## SaveWeightsForSamplerResponse Objects

```
class SaveWeightsForSamplerResponse(BaseModel)
```

### Description

Response structure after saving weights for a sampler.

### Response (200)

- **path** (string) - A tinker URI for model weights for sampling at a specific step.
```

--------------------------------

### Compute Forward Pass with Standard Loss in Python

Source: https://tinker-docs.thinkingmachines.ai/api-reference/trainingclient

Shows how to compute a forward pass for a given set of training data using a specified loss function. This method is used for calculating loss without computing gradients. It returns an APIFuture that resolves to the forward pass outputs and loss.

```python
data = [types.Datum(
    model_input=types.ModelInput.from_ints(tokenizer.encode("Hello")),
    loss_fn_inputs={"target_tokens": types.ModelInput.from_ints(tokenizer.encode("world"))}
)]
future = training_client.forward(data, "cross_entropy")
result = await future
print(f"Loss: {result.loss}")
```

--------------------------------

### Save Model Weights to Persistent Storage

Source: https://tinker-docs.thinkingmachines.ai/api-reference/trainingclient

Saves the current model weights to persistent storage under a specified name. It returns an APIFuture containing the save response, which includes the path to the saved checkpoint. This is a synchronous operation.

```python
def save_state(name: str) -> APIFuture[types.SaveWeightsResponse]:
    """
    Save model weights to persistent storage.
    Args:
      * `name`: Name for the saved checkpoint


    Returns:
      * `APIFuture` containing the save response with checkpoint path
    """
    pass
```

--------------------------------

### TrainingRun Class Definition

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Represents a training run, containing details like its unique ID, base model, owner, LoRA status, corruption status, rank, and timestamps for last requests and checkpoints.

```python
class TrainingRun(BaseModel):
    """The unique identifier for the training run"""
    training_run_id: str
    """The base model name this model is derived from"""
    base_model: str
    """The owner/creator of this model"""
    model_owner: str
    """Whether this model uses LoRA (Low-Rank Adaptation)"""
    is_lora: bool
    """Whether the model is in a corrupted state"""
    corrupted: bool
    """The LoRA rank if this is a LoRA model, null otherwise"""
    lora_rank: Optional[int] = None
    """The timestamp of the last request made to this model"""
    last_request_time: datetime
    """The most recent training checkpoint, if available"""
    last_checkpoint: Optional[str] = None
    """The most recent sampler checkpoint, if available"""
    last_sampler_checkpoint: Optional[str] = None
    """Optional metadata about this training run, set by the end-user"""
    user_metadata: Optional[Dict[str, Any]] = None
```

--------------------------------

### Non-Pipelined Training Loop

Source: https://tinker-docs.thinkingmachines.ai/clock_cycles.py

Implements a non-pipelined training loop where each batch is submitted, waited for, and then the next is submitted. This can lead to missed clock cycles due to gaps between batch completions and submissions. Requires 'time', 'tinker', and 'numpy'.

```python
import time
import tinker
from tinker import types
import numpy as np

def main_non_pipelined():
    """
    Non-pipelined training loop: Submit a batch, wait for it to complete, then submit the next.

    This approach may waste clock cycles because there's a gap between when one batch finishes
    and when the next batch is submitted.
    """
    print("\n" + "=" * 70)
    print("RUNNING NON-PIPELINED TRAINING")
    print("=" * 70)
    print(
        "In this version, we wait for each batch to complete before submitting the next."
    )
    print("This can lead to missing clock cycles during the gap between batches.\n")

    service_client = tinker.ServiceClient()
    training_client = service_client.create_lora_training_client(
        base_model="meta-llama/Llama-3.2-1B"
    )

    num_steps = 5
    last_completion_time = None
    last_clock_cycle = None
    first_clock_cycle = None
    start_time = time.time()

    for step in range(num_steps):
        step_start = time.time()
        print(f"\n[Step {step}]")

        # Submit forward-backward pass
        print(f"[Step {step}] Submitting forward_backward...")
        fwdbwd_future = training_client.forward_backward(
            [create_dummy_datum()],
            loss_fn="cross_entropy",
        )

        # Submit optimizer step
        print(f"[Step {step}] Submitting optim_step...")
        optim_future = training_client.optim_step(
            adam_params=types.AdamParams(learning_rate=1e-4)
        )

        # Wait for results
        print(f"[Step {step}] Waiting for forward_backward to complete...")
        fwdbwd_result = fwdbwd_future.result()

        print(f"[Step {step}] Waiting for optim_step to complete...")
        optim_result = optim_future.result()

        # Extract metrics (clock cycle is in fwdbwd_result.metrics)
        fwdbwd_metrics = fwdbwd_result.metrics
        current_clock_cycle = fwdbwd_metrics["clock_cycle:unique"]
        loss = fwdbwd_metrics["loss:sum"]

        if first_clock_cycle is None:
            first_clock_cycle = current_clock_cycle

        completion_time = time.time()
        step_duration = completion_time - step_start

        print(f"[Step {step}] ✓ Step completed in {step_duration:.2f}s")
        print(f"[Step {step}]   Loss: {loss:.4f}")
        print(f"[Step {step}]   Clock cycle: {current_clock_cycle}")

        # Calculate and display clock cycles elapsed and time since last completion
        if last_clock_cycle is not None:
            cycles_elapsed = current_clock_cycle - last_clock_cycle
            time_since_last = completion_time - last_completion_time
            print(
                f"[Step {step}]   Clock cycles elapsed since last step: {cycles_elapsed}"
            )
            print(f"[Step {step}]   Time since last completion: {time_since_last:.2f}s")
            if cycles_elapsed > 1:
                print(
                    f"[Step {step}]   ⚠️  MISSED {cycles_elapsed - 1} CLOCK CYCLE(S) (expected - non-pipelined wastes cycles)"
                )

        last_completion_time = completion_time
        last_clock_cycle = current_clock_cycle

    total_time = time.time() - start_time
    total_clock_cycles = current_clock_cycle - first_clock_cycle

    print("\n" + "=" * 70)
    print(f"Non-pipelined training completed: {num_steps} steps")
    print(f"  Total time: {total_time:.2f}s")
    print(f"  Total clock cycles used: {total_clock_cycles}")
    print("=" * 70 + "\n")

    return {"total_time": total_time, "total_clock_cycles": total_clock_cycles}
```

--------------------------------

### SaveWeightsResponse Object

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Response indicating the path where model weights were saved.

```APIDOC
## SaveWeightsResponse Object

### Description
Indicates the path where model weights were saved.

### Fields
- **path** (str) - A tinker URI for model weights at a specific step.
```

--------------------------------

### Call Custom Loss with forward_backward_custom (Python)

Source: https://tinker-docs.thinkingmachines.ai/llms

Demonstrates how to call a custom loss function, such as `logprob_squared_loss`, using Tinker's `forward_backward_custom` method. This involves passing the data and the custom loss function to the method, which then returns the calculated loss and associated metrics.

```python
loss, metrics = training_client.forward_backward_custom(data, logprob_squared_loss)
```

--------------------------------

### Cross-Entropy Loss Implementation in Python

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Implements standard cross-entropy loss (negative log-likelihood) for supervised learning. Optimizes policy to maximize log-probability of target tokens. Takes target token IDs and loss weights as input, produces log probabilities and summed loss value.

```python
-(weights * logp(target_tokens)).sum()
```

--------------------------------

### Create Custom Evaluator with tinker SamplingClient

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Implementation of a custom SamplingClientEvaluator class that processes dataset entries, generates model responses, and computes accuracy metrics. The evaluator uses a grading function to compare model outputs against expected answers. Dependencies include tinker library, tokenizer utilities, and rendering components. Supports customization of model name, renderer, and grading logic.

```python
from typing import Any, Callable

import tinker
from tinker import types

from tinker_cookbook import renderers
from tinker_cookbook.evaluators import SamplingClientEvaluator
from tinker_cookbook.tokenizer_utils import get_tokenizer

class CustomEvaluator(SamplingClientEvaluator):
    """
    A toy SamplingClientEvaluator that runs a custom evaluation and returns its metrics.
    """

    def __init__(
        self, 
        dataset: Any, 
        grader_fn: Callable[[str, str], bool],
        model_name: str,
        renderer_name: str,
    ):
        """
        Initialize the CustomEvaluator.
        Args:
            config: Configuration object containing all evaluation parameters
        """
        self.dataset = dataset
        self.grader_fn = grader_fn

        tokenizer = get_tokenizer(model_name)
        self.renderer = renderers.get_renderer(name=renderer_name, tokenizer=tokenizer)

    async def __call__(self, sampling_client: tinker.SamplingClient) -> dict[str, float]:
        """
        Run custom evaluation on the given sampling client and return metrics.
        Args:
            sampling_client: The sampling client to evaluate
        Returns:
            Dictionary of metrics from inspect evaluation
        """

        metrics = {}

        num_examples = len(self.dataset)
        num_correct = 0

        sampling_params = types.SamplingParams(
            max_tokens=100,
            temperature=0.7,
            top_p=1.0,
            stop=self.renderer.get_stop_sequences(),
        )

        for datum in self.dataset:
            model_input: types.ModelInput = self.renderer.build_generation_prompt(
                [renderers.Message(role="user", content=datum["input"])]
            )
            # Generate response
            r: types.SampleResponse = await sampling_client.sample_async(
                prompt=model_input, num_samples=1, sampling_params=sampling_params
            )
            tokens: list[int] = r.sequences[0].tokens
            response: renderers.Message = self.renderer.parse_response(tokens)[0]
            if self.grader_fn(response["content"], datum["output"]):
                num_correct += 1

        metrics["accuracy"] = num_correct / num_examples
        return metrics
```

```python
QA_DATASET = [
    {"input": "What is the capital of France?", "output": "Paris"},
    {"input": "What is the capital of Germany?", "output": "Berlin"},
    {"input": "What is the capital of Italy?", "output": "Rome"},
]

def grader_fn(response: str, target: str) -> bool:
    return target.lower() in response.lower()

evaluator = CustomEvaluator(
    dataset=QA_DATASET,
    grader_fn=grader_fn,
    renderer_name="llama3",
    model_name="meta-llama/Llama-3.1-8B-Instruct",
    
)

service_client = tinker.ServiceClient()
sampling_client = service_client.create_sampling_client(base_model="meta-llama/Llama-3.1-8B-Instruct")

async def main():
    result = await evaluator(sampling_client)
    print(result)

asyncio.run(main())
```

--------------------------------

### Handle Futures Synchronous Python

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Demonstrates how to handle Future objects when using synchronous Python. Shows the pattern of calling async methods from sync code and waiting for results using result_async(). Blocks until computation completes but returns immediately when request is submitted.

```python
result = client.forward_backward_async(data, loss_fn)
result = result.result_async() # Blocks until complete
```

--------------------------------

### Custom SamplingClientEvaluator Implementation in Python

Source: https://tinker-docs.thinkingmachines.ai/evals

This Python code defines a custom `SamplingClientEvaluator` class. It allows users to define their own evaluation logic, including dataset processing, response grading, and metric calculation. Dependencies include `typing`, `tinker`, and `tinker_cookbook`.

```python
from typing import Any, Callable

import tinker
from tinker import types

from tinker_cookbook import renderers
from tinker_cookbook.evaluators import SamplingClientEvaluator
from tinker_cookbook.tokenizer_utils import get_tokenizer

class CustomEvaluator(SamplingClientEvaluator):
    """
    A toy SamplingClientEvaluator that runs a custom evaluation and returns its metrics.
    """

    def __init__(
        self,
        dataset: Any,
        grader_fn: Callable[[str, str], bool],
        model_name: str,
        renderer_name: str,
    ):
        """
        Initialize the CustomEvaluator.
        Args:
            config: Configuration object containing all evaluation parameters
        """
        self.dataset = dataset
        self.grader_fn = grader_fn

        tokenizer = get_tokenizer(model_name)
        self.renderer = renderers.get_renderer(name=renderer_name, tokenizer=tokenizer)

    async def __call__(self, sampling_client: tinker.SamplingClient) -> dict[str, float]:
        """
        Run custom evaluation on the given sampling client and return metrics.
        Args:
            sampling_client: The sampling client to evaluate
        Returns:
            Dictionary of metrics from inspect evaluation
        """

        metrics = {}

        num_examples = len(self.dataset)
        num_correct = 0

        sampling_params = types.SamplingParams(
            max_tokens=100,
            temperature=0.7,
            top_p=1.0,
            stop=self.renderer.get_stop_sequences(),
        )

        for datum in self.dataset:
            model_input: types.ModelInput = self.renderer.build_generation_prompt(
                [renderers.Message(role="user", content=datum["input"])]
            )
            # Generate response
            r: types.SampleResponse = await sampling_client.sample_async(
                prompt=model_input, num_samples=1, sampling_params=sampling_params
            )
            tokens: list[int] = r.sequences[0].tokens
            response: renderers.Message = self.renderer.parse_response(tokens)[0]
            if self.grader_fn(response["content"], datum["output"]):
                num_correct += 1

        metrics["accuracy"] = num_correct / num_examples
        return metrics

```

--------------------------------

### List Checkpoints Asynchronously

Source: https://tinker-docs.thinkingmachines.ai/api-reference/restclient

Asynchronously lists all available checkpoints for a given training run ID. Returns a CheckpointsListResponse directly. This is the asynchronous counterpart to `list_checkpoints`.

```python
async def list_checkpoints_async(
        training_run_id: types.ModelID) -> types.CheckpointsListResponse:
    """
    Async version of list_checkpoints.
    """
    pass
```

--------------------------------

### Python LoadWeightsResponse Class

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Response indicating the path to loaded model weights, typically for a specific training step.

```python
class LoadWeightsResponse(BaseModel):
    path: Optional[str] = None
    """A tinker URI for model weights at a specific step"""

    type: Optional[Literal["load_weights"]] = None
```

--------------------------------

### CreateSamplingSessionResponse Class Definition

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Defines the response object for creating a new sampling session. It primarily contains the unique identifier for the newly created session.

```python
class CreateSamplingSessionResponse(BaseModel):
    """The generated sampling session ID"""
    sampling_session_id: str
```

--------------------------------

### SampledSequence Model for Generated Tokens

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Represents a single sampled sequence with generated token IDs, stop reason, and optional per-token log probabilities. Captures generation metadata including why sampling terminated and confidence scores for each token when available. Used within SampleResponse for individual sequence tracking.

```python
class SampledSequence(BaseModel):
    stop_reason: StopReason
    """Reason why sampling stopped"""

    tokens: List[int]
    """List of generated token IDs"""

    logprobs: Optional[List[float]] = None
    """Log probabilities for each token (optional)"""
```

--------------------------------

### Python ModelData Class

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Contains basic information about the model architecture and name.

```python
class ModelData(BaseModel):
    arch: Optional[str] = None

    model_name: Optional[str] = None
```

--------------------------------

### MessageCompleter Interface

Source: https://tinker-docs.thinkingmachines.ai/completers

Details the MessageCompleter interface, its parameters, and return types. This completer operates on messages for chat-like interactions.

```APIDOC
## MessageCompleter Interface

### Description
The `MessageCompleter` interface handles interactions at a higher level, processing structured messages and returning a single assistant message response, similar to standard chat APIs.

### Method
`__call__`

### Endpoint
N/A (Interface definition)

### Parameters
#### Path Parameters
None

#### Query Parameters
None

#### Request Body
- **messages** (list[renderers.Message]) - Required - A list of messages representing the conversation history.
```

--------------------------------

### Visualize Learning Rate Sweep Results

Source: https://tinker-docs.thinkingmachines.ai/supervised-learning/sweep-case-study

Plots the final loss against the learning rate using Matplotlib to visualize the results of the hyperparameter sweep. It helps in identifying the optimal learning rate that minimizes the loss.

```python
import matplotlib.pyplot as plt
df = pandas.DataFrame(data)
plt.plot(df["learning_rate"], df["final_loss"], marker='o')
plt.axhline(y=df["final_loss"].min(), color="green", linestyle="--")
plt.ylim(1.65, 1.8)
plt.xscale("log")
plt.xlabel("Learning Rate (log scale)")
plt.ylabel("Final Loss")
plt.title("Final Loss vs Learning Rate")
plt.show()
```

--------------------------------

### SaveWeightsForSamplerRequest Object Definition (Python)

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Specifies the request to save model weights for a sampler. It requires a path to store the weights.

```python
class SaveWeightsForSamplerRequest(StrictBase):
    path: str
```

--------------------------------

### Send Telemetry Data in Python

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Defines the request object for sending telemetry data. It includes the host platform name and the SDK version string.

```python
class TelemetrySendRequest(StrictBase):
    platform: str
    sdk_version: str
```

--------------------------------

### Custom Loss Functions with `forward_backward_custom`

Source: https://tinker-docs.thinkingmachines.ai/losses

Explains how to use `forward_backward_custom` to implement arbitrary differentiable loss functions, offering more control at the cost of an additional forward pass.

```APIDOC
## Custom Loss Functions with `forward_backward_custom`

### Description
The `forward_backward_custom` method allows you to define and use your own arbitrary differentiable loss functions. This provides maximum flexibility but requires an additional forward pass through the model to compute the custom loss.

### Method
`POST` (This is conceptual, as `forward_backward_custom` is a method call within the Tinker library)

### Endpoint
`training_client.forward_backward_custom_async()`

### Parameters
#### Input Tensors (via `datum.loss_fn_inputs`)
- **Custom Loss Tensors**: You will need to provide the necessary tensors required by your custom loss function within the `datum.loss_fn_inputs` dictionary. The exact tensors depend on your specific loss implementation.

#### Custom Loss Function
- **custom_loss_fn**: A callable Python function that computes the differentiable loss.
  - **Input**: This function will receive model outputs and potentially other relevant tensors (e.g., targets) as arguments.
  - **Output**: Must return a scalar tensor representing the computed loss.

### Request Example
```python
import tinker
import torch
from tinker import TensorData

# Assume model_outputs and target_data are available

# Define your custom loss function
def my_custom_loss(model_outputs, target_data):
    # Example: Mean Squared Error
    predicted = model_outputs['predictions'] # Assuming model outputs a dict
    target = target_data['targets']
    return torch.mean((predicted - target)**2)

# Create training data
datum = tinker.Datum(
    model_input=input_tokens,
    loss_fn_inputs={
        "targets": TensorData.from_torch(torch.tensor(target_tokens))
        # Add any other tensors needed by your custom loss
    }
)

# Call forward_backward_custom with your custom loss function
fwd_bwd_result = await training_client.forward_backward_custom_async(
    [datum],
    custom_loss_fn=my_custom_loss
)
```

### Response
#### Success Response (`ForwardBackwardOutput`)
- **loss_fn_outputs** (`dict`) - A dictionary containing output tensors from the custom loss computation.
  - **loss** (`scalar`) - The computed scalar value of your custom loss function.
  - Other potential diagnostics or outputs from your custom loss.

#### Response Example
```json
{
  "loss_fn_outputs": {
    "loss": 1.234
  }
}
```
```

--------------------------------

### SampleResponse Object

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Defines the structure of the response from a sampling request.

```APIDOC
## SampleResponse Object

### Description
Contains the results of a sampling request.

### Fields

- **prompt_logprobs** (array) - If `prompt_logprobs` was set to `true` in the request, this contains float32 values for every token in the prompt.
- **topk_prompt_logprobs** (array) - If `topk_prompt_logprobs` was set to a positive integer `k` in the request, this contains a list of up to `k` (token_id, logprob) tuples for every token in the prompt.
```

--------------------------------

### Define Adam Optimizer Parameters in Python

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Defines the parameters for the Adam optimizer, including learning rate, beta coefficients, and epsilon for numerical stability. This object is crucial for configuring the training process.

```python
class AdamParams(StrictBase):
    learning_rate: float
    beta1: float
    beta2: float
    eps: float
```

--------------------------------

### CreateModelRequest Class Definition

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Defines the request object for creating a new model. It includes optional metadata that can be provided by the end-user about the model or training run.

```python
class CreateModelRequest(StrictBase):
    """Optional metadata about this model/training run, set by the end-user"""
    user_metadata: Optional[Dict[str, Any]] = None
```

--------------------------------

### Define Forward/Backward Pass Input in Python

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Defines the input structure for a forward/backward pass. It includes the data, the fully qualified path to the loss function, and optional configuration parameters for the loss function.

```python
class ForwardBackwardInput(StrictBase):
    data: Any
    loss_fn: str
    loss_fn_config: Optional[Dict[str, Any]] = None
```

--------------------------------

### SaveWeightsRequest Object

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Request object for saving model weights.

```APIDOC
## SaveWeightsRequest Object

### Description
Request object for saving model weights.

### Fields

- **path** (string) - A file/directory name for the weights.
```

--------------------------------

### ForwardBackwardOutput Class Definition

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Defines the structure for ForwardBackwardOutput, used in training processes. It includes the output type of the loss function, a dictionary for loss function outputs, and training metrics.

```python
class ForwardBackwardOutput(BaseModel):
    """The type of the ForwardBackward output. Can be one of [...] TODO"""
    loss_fn_output_type: Any
    loss_fn_outputs: Dict[str, TensorData]
    metrics: Dict[str, Any]
```

--------------------------------

### Calling Custom Loss with `forward_backward_custom` (Python)

Source: https://tinker-docs.thinkingmachines.ai/losses

Demonstrates how to invoke Tinker's `forward_backward_custom` method, passing in data and a custom loss function (e.g., `logprob_squared_loss`). This allows for gradient computation using user-defined loss calculations, returning the computed loss and associated metrics.

```python
loss, metrics = training_client.forward_backward_custom(data, logprob_squared_loss)
```

--------------------------------

### Unpublish Model Checkpoint using Tinker CLI

Source: https://tinker-docs.thinkingmachines.ai/publish-weights

This command removes a previously published checkpoint, revoking community access. Similar to publishing, it requires the checkpoint path in the format 'tinker://<run_id>/weights/<checkpoint_id>'.

```bash
tinker checkpoint unpublish $TINKER_CHECKPOINT_PATH
```

--------------------------------

### TokenCompleter Interface for RL - Python

Source: https://tinker-docs.thinkingmachines.ai/completers

Defines the TokenCompleter interface, used by RL algorithms for token-level operations. It accepts model input and stop conditions, returning generated tokens with optional log probabilities.

```python
class TokenCompleter:
    async def __call__(
        self, model_input: types.ModelInput, stop: StopCondition
    ) -> TokensWithLogprobs:

```

--------------------------------

### SaveWeightsForSamplerResponse Object Definition (Python)

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Public response object for saving sampler weights, providing the tinker URI where the weights are stored.

```python
class SaveWeightsForSamplerResponse(BaseModel):
    path: str
```

--------------------------------

### Policy Gradient: Importance Sampling

Source: https://tinker-docs.thinkingmachines.ai/llms

Implements a variant of the policy gradient objective using importance sampling to handle differences between the learner and sampling policies.

```APIDOC
## Policy gradient: importance_sampling

### Description
Implements a policy gradient objective using importance sampling to remove bias when the learner policy $p$ differs from the sampling policy $q$. This is typically used in bandit settings.

### Method
Not applicable (Function implementation)

### Endpoint
Not applicable (Function implementation)

### Parameters
#### Input tensors
- **target_tokens** (array[(N,), int]) - Target token IDs (from the sampler $q$)
- **logprobs** (array[(N,), float]) - Reference log probabilities $q$ for the target tokens
- **advantages** (array[(N,), float]) - Advantage values for RL

#### Output tensors
- **logprobs** (array[(N,), float]) - Log probabilities $p$ for the target tokens

#### Output diagnostics
- **loss:sum** (scalar) - Sum of importance-weighted policy gradient losses

### Request Example
```json
{
  "target_tokens": [4, 5, 6],
  "logprobs": [-0.2, -0.6, -0.4],
  "advantages": [0.1, -0.2, 0.3]
}
```

### Response
#### Success Response (200)
- **logprobs** (array[(N,), float]) - Log probabilities $p$ for the target tokens
- **loss:sum** (scalar) - Sum of importance-weighted policy gradient losses

#### Response Example
```json
{
  "logprobs": [-0.15, -0.55, -0.35],
  "loss:sum": 0.18
}
```
```

--------------------------------

### TelemetrySendRequest Object

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Request object for sending telemetry data, including platform and SDK version.

```APIDOC
## TelemetrySendRequest Object

### Description
Data payload for sending telemetry.

### Fields
- **platform** (str) - Host platform name.
- **sdk_version** (str) - SDK version string.
```

--------------------------------

### Asynchronously Save Model Weights to Persistent Storage

Source: https://tinker-docs.thinkingmachines.ai/api-reference/trainingclient

An asynchronous counterpart to the `save_state` function. It saves model weights to persistent storage with a given name without blocking the execution thread. The response is an APIFuture containing the save details.

```python
async def save_state_async(name: str) -> APIFuture[types.SaveWeightsResponse]:
    """
    Async version of save_state.
    """
    pass
```

--------------------------------

### POST /checkpoints/unpublish

Source: https://tinker-docs.thinkingmachines.ai/api-reference/restclient

Unpublishes a checkpoint to make it private.

```APIDOC
## POST /checkpoints/unpublish

### Description
Unpublish a checkpoint to make it private. This action restricts access to a checkpoint, making it no longer publicly available.

### Method
POST

### Endpoint
`/checkpoints/unpublish`

### Parameters
#### Request Body
*The request body structure for unpublishing a checkpoint is not explicitly defined in the provided text. It likely requires the `training_run_id` and `checkpoint_id`.*
- **training_run_id** (string) - Required - The ID of the training run.
- **checkpoint_id** (string) - Required - The ID of the checkpoint to unpublish.

### Request Example
```python
# Assuming rest_client is initialized
# The exact method call might be unpublish_checkpoint_from_tinker_path
# and the parameters might differ slightly based on implementation details.
# Example assuming a direct unpublish call:
# rest_client.unpublish_checkpoint("run-id", "checkpoint-to-unpublish")

# Using unpublish_checkpoint_from_tinker_path as described:
# rest_client.unpublish_checkpoint_from_tinker_path("tinker://run-id/weights/checkpoint-001")
```

### Response
#### Success Response (200)
*The response details for a successful unpublish operation are not specified. It might return a confirmation message or simply a success status.* 

#### Response Example
*Example based on common API patterns:*
```json
{
  "message": "Checkpoint unpublished successfully."
}
```
```

--------------------------------

### SamplingParams Object Definition (Python)

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Defines the parameters for controlling the sampling process during text generation. Includes settings for maximum tokens, random seed, stop sequences, temperature, top-k, and top-p sampling.

```python
class SamplingParams(BaseModel):
    max_tokens: int
    seed: Optional[int] = None
    stop: Optional[Union[str, List[str]]] = None
    temperature: float = 0.7
    top_k: int = -1
    top_p: float = 1.0
```

--------------------------------

### Datum Class and convert_tensors Method

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Represents a data point, likely for training or inference. Includes a method `convert_tensors` to handle conversion of torch Tensors and numpy arrays to TensorData.

```python
class Datum(StrictBase):
    """Dictionary mapping field names to tensor data"""
    loss_fn_inputs: Dict[str, TensorData]

    @classmethod
    """Convert torch.Tensor and numpy arrays to TensorData in loss_fn_inputs during construction."""
    def convert_tensors(cls, data: Any) -> Any:
        # Implementation details for converting tensors would go here
        pass
```

--------------------------------

### SaveWeightsRequest Class Definition

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Defines the request object for saving model weights. It requires a path, which can be a file or directory name, to store the weights.

```python
class SaveWeightsRequest(StrictBase):
    """A file/directory name for the weights"""
    path: str
```

--------------------------------

### Save and load training state in Tinker

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Saves or loads the full training state including model weights and optimizer state. Use these methods when you need to fully resume training. The save_state method preserves optimizer state like momentum and learning rate schedules.

```python
# Save a checkpoint that you can resume from
resume_path = training_client.save_state(name="0010").result().path

# Load that checkpoint
training_client.load_state(resume_path)
```

--------------------------------

### LoadWeightsResponse Object Definition (Python)

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Response object indicating the successful loading of model weights, providing the tinker URI of the loaded weights.

```python
class LoadWeightsResponse(BaseModel):
    path: str
```

--------------------------------

### Represent Optimization Step Response in Python

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Represents the response object for an optimization step, primarily containing metrics. This is used to return performance indicators after an optimization process.

```python
class OptimStepResponse(BaseModel):
    metrics: Dict[str, float]
```

--------------------------------

### MessageCompleter Return Type

Source: https://tinker-docs.thinkingmachines.ai/completers

Describes the `renderers.Message` object returned by the `MessageCompleter`.

```APIDOC
### Response
#### Success Response (200)
- **message** (renderers.Message) - The generated assistant message response.
```

--------------------------------

### CreateModelRequest Object

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Defines the request body for creating a new model.

```APIDOC
## CreateModelRequest Object

### Description
Request object for creating a new model.

### Fields

- **base_model** (string) - Optional metadata about this model/training run, set by the end-user.
```

--------------------------------

### Define Sampling Request in Python

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Defines the request object for generating samples. It specifies the number of samples to generate.

```python
class SampleRequest(StrictBase):
    num_samples: int
```

--------------------------------

### ParsedCheckpointTinkerPath Object

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Represents a parsed Tinker path for a checkpoint, extracting its components.

```APIDOC
## ParsedCheckpointTinkerPath Object

### Description
Parsed components of a checkpoint's Tinker path.

### Fields
- **tinker_path** (str) - The Tinker path to the checkpoint.
- **training_run_id** (str) - The training run ID.
- **checkpoint_type** (str) - The type of checkpoint (training or sampler).
- **checkpoint_id** (str) - The checkpoint ID.

### Methods
- **from_tinker_path(cls, tinker_path: str) -> "ParsedCheckpointTinkerPath"**: Parses a Tinker path into its components.
```

--------------------------------

### Handle Futures Asynchronous Python

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Shows the double await pattern for asynchronous Python usage. First await submits the request and ensures ordering, second await waits for computation completion. Required for non-blocking concurrent operations with proper request sequencing.

```python
result = await client.forward_backward_async(data, loss_fn)
result = await result.result_async()
```

--------------------------------

### Datum Object for Training Data

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Represents a data point used in training, including loss function inputs.

```APIDOC
## Datum Object

### Description
Represents a single data instance for training.

### Fields

- **loss_fn_inputs** (object) - A dictionary mapping field names to tensor data.

### Methods

- **convert_tensors**(cls, data: Any) -> Any
  Convert torch.Tensor and numpy arrays to TensorData in loss_fn_inputs during construction.
```

--------------------------------

### TryAgainResponse Object

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Indicates that a request is still pending and provides its request ID.

```APIDOC
## TryAgainResponse Object

### Description
Response indicating a request is still pending.

### Fields
- **request_id** (str) - The request ID that is still pending.
```

--------------------------------

### Python Datum Class for Tensor Conversion

Source: https://tinker-docs.thinkingmachines.ai/llms-full

The Datum class handles input data, converting PyTorch Tensors and NumPy arrays to TensorData within 'loss_fn_inputs' during object construction. It supports automatic conversion for specified keys based on a mapping.

```python
class Datum(StrictBase):
    loss_fn_inputs: LossFnInputs
    """Dictionary mapping field names to tensor data"""

    model_input: ModelInput

    @model_validator(mode="before")
    @classmethod
    def convert_tensors(cls, data: Any) -> Any:
        """Convert torch.Tensor and numpy arrays to TensorData in loss_fn_inputs during construction."""
        if isinstance(data, dict) and "loss_fn_inputs" in data:
            loss_fn_inputs = data["loss_fn_inputs"]
            if isinstance(loss_fn_inputs, dict):
                converted_inputs = {}
                for key, value in loss_fn_inputs.items():
                    converted_inputs[key] = cls._maybe_convert_array(key, value)
                data = dict(data)  # Make a copy
                data["loss_fn_inputs"] = converted_inputs
        return data

    @classmethod
    def _maybe_convert_array(cls, key: str, value: Any) -> Any:
        """Convert torch.Tensor, numpy array, or 1-D list to TensorData if needed."""
        if _HAVE_TORCH and isinstance(value, torch.Tensor):
            return TensorData.from_torch(value)
        elif isinstance(value, np.ndarray):
            return TensorData.from_numpy(value)
        elif isinstance(value, list):
            # assume it's 1d and infer the dtype from the key
            return TensorData(data=value, dtype=_key_to_type[key], shape=[len(value)])
        else:
            return value


_key_to_type = {
    "target_tokens": "int64",
    "weights": "float32",
    "advantages": "float32",
    "logprobs": "float32",
}
```

--------------------------------

### SampledSequence Object

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Represents a sequence of tokens generated during sampling, including stop reason and log probabilities.

```APIDOC
## SampledSequence Object

### Description
Represents a sequence of generated tokens during sampling.

### Fields
- **stop_reason** (str) - Reason why sampling stopped.
- **tokens** (list) - List of generated token IDs.
- **logprobs** (list, optional) - Log probabilities for each token.
```

--------------------------------

### Determine Optimal Learning Rate from Sweep Data

Source: https://tinker-docs.thinkingmachines.ai/supervised-learning/sweep-case-study

Calculates and prints the optimal learning rate by finding the minimum value of the final loss from the collected sweep data. This function identifies the learning rate that yielded the best performance.

```python
optimal_lr = df["learning_rate"][df["final_loss"].idxmin()]
print(f"The optimal LR is {optimal_lr:.2e}")
```

--------------------------------

### ModelInput Object

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Represents input data for a model, composed of chunks or sequences of tokens.

```APIDOC
## ModelInput Object

### Description
Represents input data for a model, composed of chunks or sequences of tokens.

### Fields
- **chunks** (list) - Sequence of input chunks.

### Methods
- **from_ints(cls, tokens: List[int]) -> "ModelInput"**: Creates a ModelInput from a list of integers.
- **to_ints() -> List[int]**: Converts the ModelInput to a list of integers.
- **length() -> int**: Returns the total context length.
- **empty(cls) -> "ModelInput"**: Creates an empty ModelInput.
- **append(chunk: ModelInputChunk) -> "ModelInput"**: Appends a chunk and returns a new ModelInput.
- **append_int(token: int) -> "ModelInput"**: Appends an integer token and returns a new ModelInput.
```

--------------------------------

### MessageCompleter Interface for Chat - Python

Source: https://tinker-docs.thinkingmachines.ai/completers

Defines the MessageCompleter interface, operating at a higher level with structured messages similar to chat APIs. It takes a list of messages and returns a single assistant message response.

```python
class MessageCompleter:
    async def __call__(self, messages: list[renderers.Message]) -> renderers.Message:

```

--------------------------------

### Represent Sampled Sequence in Python

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Defines the structure for a sampled sequence, including the reason for stopping sampling, the list of generated token IDs, and optional log probabilities for each token.

```python
class SampledSequence(BaseModel):
    stop_reason: str
    tokens: List[int]
    logprobs: Optional[List[float]]
```

--------------------------------

### SessionEndEvent Object

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Details the `SessionEndEvent` object, used for telemetry.

```APIDOC
## SessionEndEvent Object

### Description
Telemetry event indicating the end of a session.

### Fields

- **duration** (string) - ISO 8601 duration string.
- **event** (string) - Telemetry event type.
- **severity** (string) - Log severity level.
```

--------------------------------

### Save model weights for sampling in Tinker

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Saves a copy of model weights suitable for sampling. This is faster and uses less storage than saving full training state. Requires a name parameter to identify the checkpoint.

```python
# Setup
import tinker
service_client = tinker.ServiceClient()
training_client = service_client.create_lora_training_client(
    base_model="meta-llama/Llama-3.2-1B", rank=32
)

# Save a checkpoint that you can use for sampling
sampling_path = training_client.save_weights_for_sampler(name="0000").result().path

# Create a sampling client with that checkpoint
sampling_client = service_client.create_sampling_client(model_path=sampling_path) #
```

```python
sampling_client = training_client.save_weights_and_get_sampling_client(name="0000")
```

--------------------------------

### Proximal Policy Optimization (PPO) Loss Calculation (Python)

Source: https://tinker-docs.thinkingmachines.ai/losses

Implements the Proximal Policy Optimization (PPO) loss calculation using PyTorch. It computes the probability ratio between target and sampling policies, applies clipping to stabilize updates, and calculates the final PPO objective by taking the minimum of the clipped and unclipped objectives. This function is crucial for PPO's stability.

```python
# Compute probability ratio
prob_ratio = torch.exp(target_logprobs - sampling_logprobs)
# Apply clipping
clipped_ratio = torch.clamp(prob_ratio, clip_low_threshold, clip_high_threshold)
# Compute both objectives
unclipped_objective = prob_ratio * advantages
clipped_objective = clipped_ratio * advantages
# Take minimum (most conservative)
ppo_objective = torch.min(unclipped_objective, clipped_objective)
# PPO loss is negative of objective
loss = -ppo_objective.sum()
```

--------------------------------

### SaveWeightsForSamplerResponseInternal Object Definition (Python)

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Internal response object for saving sampler weights, containing the tinker URI of the saved weights and the associated sampling session ID.

```python
class SaveWeightsForSamplerResponseInternal(BaseModel):
    path: str
    sampling_session_id: str
```

--------------------------------

### Checkpoint Object

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Details about a specific model checkpoint, including its ID, type, and location.

```APIDOC
## Checkpoint Object

### Description
Information about a model checkpoint.

### Fields
- **checkpoint_id** (str) - The checkpoint ID.
- **checkpoint_type** (str) - The type of checkpoint (training or sampler).
- **time** (datetime) - The time when the checkpoint was created.
- **tinker_path** (str) - The tinker path to the checkpoint.
- **size_bytes** (int) - The size of the checkpoint in bytes.
- **public** (bool) - Whether the checkpoint is publicly accessible.
```

--------------------------------

### Save Weights Response in Python

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Represents the response after saving weights, containing the Tinker URI where the model weights were saved.

```python
class SaveWeightsResponse(BaseModel):
    path: str
```

--------------------------------

### UnhandledExceptionEvent Object

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Telemetry event for unhandled exceptions.

```APIDOC
## UnhandledExceptionEvent Object

### Description
Telemetry event for unhandled exceptions.

### Fields

- **event** (string) - Telemetry event type.
- **severity** (string) - Log severity level.
- **traceback** (string) - Optional Python traceback string.
```

--------------------------------

### Cursor Class Definition

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Represents a cursor for pagination, used to navigate through lists of items. It includes offset, limit, and the total count of available items.

```python
class Cursor(BaseModel):
    """The offset used for pagination"""
    offset: int
    """The maximum number of items requested"""
    limit: int
    """The total number of items available"""
    total_count: int
```

--------------------------------

### Define Image Asset Pointer Chunk in Python

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Represents a chunk of data pointing to an image asset. It includes image format, dimensions, location (path or URL), and the number of tokens it represents.

```python
class ImageAssetPointerChunk(StrictBase):
    format: str
    height: int
    location: str
    tokens: int
    width: int
```

--------------------------------

### Overlap Requests Performance Python

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Demonstrates performance optimization by submitting multiple requests concurrently while previous ones are still running. Critical for Tinker's discrete clock cycles (~10 seconds each) to avoid missing cycles. Submit next request immediately after previous one, then retrieve all results.

```python
# Submit first request
future1 = await client.forward_backward_async(batch1, loss_fn)

# Submit second request immediately (don't wait for first to finish)
future2 = await client.forward_backward_async(batch2, loss_fn)

# Now retrieve results
result1 = await future1.result_async()
result2 = await future2.result_async()
```

--------------------------------

### ImageChunk Object

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Defines the structure for image data, including dimensions and token count.

```APIDOC
## ImageChunk Object

### Description
Represents a chunk of image data with associated metadata.

### Fields

- **data** (bytes) - Image data as bytes.
- **format** (string) - Image format (e.g., JPEG, PNG).
- **height** (integer) - Image height in pixels.
- **tokens** (integer) - Number of tokens this image represents.
- **width** (integer) - Image width in pixels.
- **expected_tokens** (integer) - Expected number of tokens this image represents. This is advisory; the backend computes the actual token count.

### Methods

- **validate_data**(cls, value: Union[bytes, str]) -> bytes
  Deserialize base64 string to bytes if needed.
- **serialize_data**(value: bytes) -> str
  Serialize bytes to base64 string for JSON.
```

--------------------------------

### Handling Futures in Sync and Async Python

Source: https://tinker-docs.thinkingmachines.ai/async

Illustrates how to obtain results from a Future object. In sync Python, `future.result()` is used. In async Python, an initial `await` submits the request, and a second `await` on the future retrieves the result.

```python
# Sync Python
future = client.forward_backward(data, loss_fn)
result = future.result() # Blocks until complete

# Async Python
future = await client.forward_backward_async(data, loss_fn)
result = await future
```

--------------------------------

### Importance Sampling Policy Gradient Objective

Source: https://tinker-docs.thinkingmachines.ai/losses

Shows the implementation step for the importance sampling policy gradient objective in RL. This involves calculating the probability ratio between the learner policy and the sampling policy, which is used to correct bias in policy gradient estimation.

```python
# Compute probability ratio
prob_ratio = torch.exp(target_logprobs - sampling_logprobs)
```

--------------------------------

### Tinker AI Training Configuration Options

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

These boolean flags control the addition of LoRA adapters to different layers within a model. `train_unembed` enables LoRA for the unembedding layer, `train_mlp` for MLP and MoE layers, and `train_attn` for attention layers.

```python
train_unembed: bool
train_mlp: bool
train_attn: bool
```

--------------------------------

### Python ForwardBackwardInput Class

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Defines the input structure for a forward/backward pass, containing a list of 'Datum' objects and the type of loss function to be used.

```python
class ForwardBackwardInput(StrictBase):
    data: List[Datum]
    """Array of input data for the forward/backward pass"""

    loss_fn: LossFnType
    """Fully qualified function path for the loss function"""
```

--------------------------------

### Cross-Entropy Loss Calculation in Tinker

Source: https://tinker-docs.thinkingmachines.ai/losses

Illustrates the calculation of the cross-entropy loss for supervised learning in Tinker. It involves computing element-wise loss using target log-probabilities and weights, followed by a sum reduction to obtain the total scalar loss.

```python
# Apply weights and compute elementwise loss
elementwise_loss = -target_logprobs * weights
# Apply sum reduction to get the total loss
loss = elementwise_loss.sum()  # scalar
```

--------------------------------

### Unpublish Checkpoint from Tinker Path

Source: https://tinker-docs.thinkingmachines.ai/api-reference/restclient

Unpublishes a checkpoint referenced by a Tinker path, making it private again. This operation can only be performed by the exact owner of the training run. It takes a Tinker path string as input and returns a Future that completes when the unpublishing is done. Raises HTTPExceptions for various error conditions like invalid paths, not found, or conflicts.

```python
def unpublish_checkpoint_from_tinker_path(
        tinker_path: str) -> ConcurrentFuture[None]

# Example Usage:
future = rest_client.unpublish_checkpoint_from_tinker_path("tinker://run-id/weights/0001")
future.result()  # Wait for completion
print("Checkpoint unpublished successfully")
```

```python
async def unpublish_checkpoint_from_tinker_path_async(
        tinker_path: str) -> None
```

--------------------------------

### APIFuture: Abstract Base Class for Awaitable Futures

Source: https://tinker-docs.thinkingmachines.ai/api-reference/apifuture

The APIFuture class serves as an abstract base class for futures, offering a unified interface to handle asynchronous operations. It allows results to be accessed either synchronously via `.result()` or asynchronously via `await` or `.result_async()`, making it adaptable for various application contexts. It is generic, accepting a type parameter `T` for the result.

```python
from abc import ABC
from typing import TypeVar, Generic

T = TypeVar('T')

class APIFuture(ABC, Generic[T]):
    """Abstract base class for futures that can be awaited or accessed synchronously."""
    async def result_async(self, timeout: float | None = None) -> T:
        """Get the result asynchronously with optional timeout."""
        raise NotImplementedError

    def result(self, timeout: float | None = None) -> T:
        """Get the result synchronously with optional timeout."""
        raise NotImplementedError

    async def __await__(self):
        """Allows the future to be directly awaited."""
        return await self.result_async()

```

--------------------------------

### TokenCompleter Interface Definition (Python)

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Defines the asynchronous interface for a TokenCompleter, which operates on tokens and is used by RL algorithms. It takes model input and stop conditions, returning generated tokens with optional log probabilities.

```python
class TokenCompleter:
    async def __call__(
        self, model_input: types.ModelInput, stop: StopCondition
    ) -> TokensWithLogprobs:

```

--------------------------------

### GenericEvent Object

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Represents a generic telemetry event with type, name, severity, and data payload.

```APIDOC
## GenericEvent Object

### Description
A generic telemetry event.

### Fields
- **event** (str) - Telemetry event type.
- **event_name** (str) - Low-cardinality event name.
- **severity** (str) - Log severity level.
- **event_data** (dict) - Arbitrary structured JSON payload.
```

--------------------------------

### Python ForwardBackwardOutput Class

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Represents the output of a forward/backward pass, including the type of loss function output, the actual loss function outputs, and training metrics.

```python
class ForwardBackwardOutput(BaseModel):
    loss_fn_output_type: str
    """The type of the ForwardBackward output. Can be one of [...] TODO"""

    loss_fn_outputs: List[LossFnOutput]
    """Dictionary mapping field names to tensor data"""

    metrics: Dict[str, float]
    """Training metrics as key-value pairs"""
```

--------------------------------

### Dtype Conversion Helper Functions

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Utility functions for converting between TensorDtype and framework-specific dtype representations. Handles conversions between TensorData's internal dtype representation and NumPy/PyTorch dtype systems. Limited to float32 and int64 types.

```python
def _convert_tensor_dtype_to_numpy(dtype: TensorDtype) -> npt.DTypeLike:
    """Convert TensorDtype to numpy dtype-like."""
    if dtype == "float32":
        return np.float32
    elif dtype == "int64":
        return np.int64
    else:
        raise ValueError(f"Unsupported TensorDtype: {dtype}")


def _convert_tensor_dtype_to_torch(dtype: TensorDtype) -> "torch.dtype":
    """Convert TensorDtype to torch dtype."""
    if not _HAVE_TORCH:
        raise ImportError("PyTorch is not installed. Cannot convert to torch dtype.")
    import torch

    if dtype == "float32":
        return torch.float32
    elif dtype == "int64":
        return torch.int64
    else:
        raise ValueError(f"Unsupported TensorDtype: {dtype}")


def _convert_numpy_dtype_to_tensor(dtype: np.dtype[Any]) -> TensorDtype:
    """Convert numpy dtype to TensorDtype."""
    if dtype.kind == "f":
        return "float32"
    elif dtype.kind == "i":
        return "int64"
    else:
        raise ValueError(f"Unsupported numpy dtype: {dtype}")


def _convert_torch_dtype_to_tensor(dtype: "torch.dtype") -> TensorDtype:
    """Convert torch dtype to TensorDtype."""
    # torch.dtype objects have .is_floating_point
    if getattr(dtype, "is_floating_point", False):
        return "float32"
    else:
        return "int64"
```

--------------------------------

### UnhandledExceptionEvent Class Definition

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Represents a telemetry event for an unhandled exception. Includes event type, severity, and an optional traceback.

```python
class UnhandledExceptionEvent(BaseModel):
    """Telemetry event type"""
    event: str
    """Log severity level"""
    severity: str
    """Optional Python traceback string"""
    traceback: Optional[str] = None
```

--------------------------------

### Parse Checkpoint Tinker Path in Python

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Represents a parsed checkpoint Tinker path, extracting components like the Tinker path, training run ID, checkpoint type, and checkpoint ID. It includes a class method to facilitate parsing from a given Tinker path string.

```python
class ParsedCheckpointTinkerPath(BaseModel):
    tinker_path: str
    training_run_id: str
    checkpoint_type: str
    checkpoint_id: str

    @classmethod
    def from_tinker_path(cls, tinker_path: str) -> "ParsedCheckpointTinkerPath":
        ...
```

--------------------------------

### Define NotFoundError Exception (HTTP 404)

Source: https://tinker-docs.thinkingmachines.ai/api-reference/exceptions

The `NotFoundError` is raised for HTTP 404 errors, indicating that the requested resource could not be found on the API server. This exception inherits from `APIStatusError`.

```python
class NotFoundError(APIStatusError)

```

--------------------------------

### ImageChunk Class and Methods

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Represents a chunk of image data, including its bytes, format, dimensions, and token information. Provides methods for data validation and serialization.

```python
class ImageChunk(StrictBase):
    """Image data as bytes"""
    data: bytes
    """Image format"""
    format: str
    """Image height in pixels"""
    height: int
    """Number of tokens this image represents"""
    tokens: int
    """Image width in pixels"""
    width: int
    """Expected number of tokens this image represents. This is only advisory: the tinker backend will compute the number of tokens from the image, and we can fail requests quickly if the tokens does not match expected_tokens."""
    expected_tokens: Optional[int] = None

    @classmethod
    """Deserialize base64 string to bytes if needed."""
    def validate_data(cls, value: Union[bytes, str]) -> bytes:
        # Implementation details for validating data would go here
        pass

    """Serialize bytes to base64 string for JSON."""
    def serialize_data(value: bytes) -> str:
        # Implementation details for serializing data would go here
        pass
```

--------------------------------

### AwaitableConcurrentFuture: Bridging concurrent.futures and asyncio

Source: https://tinker-docs.thinkingmachines.ai/api-reference/apifuture

AwaitableConcurrentFuture implements the APIFuture interface by wrapping a standard `concurrent.futures.Future`. This class is vital for integrating Python's traditional threading/multiprocessing futures with the asyncio event loop, enabling seamless use of synchronous futures in asynchronous code. It provides methods for both synchronous (`.result()`) and asynchronous (`await` or `.result_async()`) result retrieval.

```python
from concurrent.futures import Future as ConcurrentFuture

class AwaitableConcurrentFuture(APIFuture[T]):
    """Implementation of APIFuture that wraps a concurrent.futures.Future."""
    def __init__(self, future: ConcurrentFuture[T]):
        self._future = future

    def result(self, timeout: float | None = None) -> T:
        """Get the result synchronously with optional timeout."""
        try:
            return self._future.result(timeout=timeout)
        except Exception as e:
            raise e # Re-raise any exception from the underlying future

    async def result_async(self, timeout: float | None = None) -> T:
        """Async version of result."""
        # This is a simplification; a real implementation might use loop.run_in_executor
        # or other methods to bridge sync/async properly without blocking.
        # For demonstration, we call the sync result which will block if not already done.
        # In a real asyncio scenario, you'd ensure the underlying future is compatible or use
        # a mechanism to run blocking calls in a separate thread.
        if timeout is not None:
            # Basic timeout handling for async perspective, still relies on sync .result()
            # A more robust solution would involve asyncio.wait_for or similar
            start_time = time.monotonic()
            while not self._future.done():
                await asyncio.sleep(0.01) # Small sleep to yield control
                if time.monotonic() - start_time > timeout:
                    raise TimeoutError("Operation timed out")
        return self.result(timeout=timeout) # Call the synchronous result retrieval

    def future(self) -> ConcurrentFuture[T]:
        """Get the underlying concurrent.futures.Future."""
        return self._future

    async def __await__(self):
        """Allows the future to be directly awaited."""
        return await self.result_async()

```

--------------------------------

### Define Logprob Squared Loss Function (Python)

Source: https://tinker-docs.thinkingmachines.ai/llms

Defines a custom loss function in Python that calculates the sum of squared log probabilities. This function takes a list of Datum objects and a list of PyTorch tensors as input and returns the computed loss and a dictionary of metrics. It can be used with Tinker's `forward_backward_custom` method.

```python
def logprob_squared_loss(data: list[Datum], logprobs: list[torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
    loss = (logprobs ** 2).sum()
    return loss, {"logprob_squared_loss": loss.item()}
```

--------------------------------

### Type Definitions and Data Models

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Defines type aliases and data models for the TensorData system including TensorDtype type alias and UnloadModelResponse model for API responses.

```python
TensorDtype: TypeAlias = Literal["int64", "float32"]
```

```python
class UnloadModelResponse(BaseModel):
    model_id: ModelID

    type: Optional[Literal["unload_model"]] = None
```

--------------------------------

### MessageCompleter Interface Definition (Python)

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Defines the asynchronous interface for a MessageCompleter, which operates on structured messages and is used with a renderer. It takes a list of messages and returns a single assistant message response.

```python
class MessageCompleter:
    async def __call__(self, messages: list[renderers.Message]) -> renderers.Message:

```

--------------------------------

### Compute Importance-Weighted Loss (Python)

Source: https://tinker-docs.thinkingmachines.ai/losses

Calculates the importance-weighted loss for policy gradient methods. It takes target tokens, their log probabilities, and advantage values as input, outputting the summed loss. This is a fundamental component for policy optimization algorithms.

```python
loss = -(prob_ratio * advantages).sum()
```

--------------------------------

### Define AuthenticationError Exception (HTTP 401)

Source: https://tinker-docs.thinkingmachines.ai/api-reference/exceptions

The `AuthenticationError` is raised for HTTP 401 errors, signifying that the authentication credentials provided were missing or invalid. This exception inherits from `APIStatusError`.

```python
class AuthenticationError(APIStatusError)

```

--------------------------------

### Represent Generic Telemetry Event in Python

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Defines a generic telemetry event structure. It includes the event type, name, severity level, and an arbitrary JSON payload for event data.

```python
class GenericEvent(BaseModel):
    event: str
    event_name: str
    severity: str
    event_data: Dict[str, Any]
```

--------------------------------

### TensorData Object Definition and Conversion Methods (Python)

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Represents tensor data, including its flattened numerical data and optional shape. It provides methods to convert the data into numpy and PyTorch tensor formats.

```python
class TensorData(StrictBase):
    data: List[Union[int, float]]
    shape: Optional[Tuple[int, ...]] = None

    def to_numpy(self) -> npt.NDArray[Any]:
        # ... implementation ...
        pass

    def to_torch(self) -> "torch.Tensor":
        # ... implementation ...
        pass
```

--------------------------------

### TensorData Objects

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Represents tensor data, including its flattened array, optional shape, and methods to convert to numpy or torch tensors.

```APIDOC
## TensorData Objects

```
class TensorData(StrictBase)
```

### Description

Represents tensor data.

### Parameters

#### Request Body

- **data** (array of numbers) - Required - Flattened tensor data as array of numbers.
- **shape** (array of integers) - Optional - The shape of the tensor (see PyTorch tensor.shape). The shape of a one-dimensional list of length N is `(N,)`. Can usually be inferred if not provided, and is generally inferred as a 1D tensor.

### Methods

- **to_numpy()** - Convert TensorData to numpy array.
- **to_torch()** - Convert TensorData to torch tensor.
```

--------------------------------

### Understanding Futures in Tinker

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Most Tinker API methods are non-blocking and return a Future object. You must explicitly wait for the result using `.result_async()`.

```APIDOC
## Understanding Futures

Most Tinker API methods are **non-blocking**, but may take a little while to run. They return immediately with a `Future` object that acknowledges that your request has been submitted. To get the actual result, you must explicitly wait:

**Sync Python:**
```python
result = client.forward_backward_async(data, loss_fn)
result = result.result_async() # Blocks until complete
```

**Async Python (note the double await):**
```python
result = await client.forward_backward_async(data, loss_fn)
result = await result.result_async()
```

After the first `await`, you're guaranteed that the request has been submitted, which ensures that it'll be ordered correctly relative to other requests. The second `await` waits for the actual computation to finish and returns the numerical outputs. For operations like `forward_backward`, the second `await` also guarantees that operation has been applied to the model---for `forward_backward`, this means that the gradients have been accumulated in the model's optimizer state.
```

--------------------------------

### Python Type Alias for LossFnOutput

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Defines 'LossFnOutput' as a type alias for a dictionary mapping string keys to TensorData objects.

```python
LossFnOutput: TypeAlias = Dict[str, TensorData]
```

--------------------------------

### Delete Checkpoint Asynchronously by Tinker Path

Source: https://tinker-docs.thinkingmachines.ai/api-reference/restclient

Asynchronously deletes a checkpoint referenced by its tinker path. Returns None upon successful deletion. This is the asynchronous counterpart to `delete_checkpoint_from_tinker_path`.

```python
async def delete_checkpoint_from_tinker_path_async(tinker_path: str) -> None:
    """
    Async version of delete_checkpoint_from_tinker_path.
    """
    pass
```

--------------------------------

### Define Logprob Squared Loss Function (Python)

Source: https://tinker-docs.thinkingmachines.ai/losses

Implements a custom loss function that calculates the sum of squared log probabilities. This function takes a list of Datum objects and a list of PyTorch log probability tensors as input, returning the computed loss and a dictionary of metrics. It's intended for use with Tinker's `forward_backward_custom` method.

```python
def logprob_squared_loss(data: list[Datum], logprobs: list[torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
    loss = (logprobs ** 2).sum()
    return loss, {"logprob_squared_loss": loss.item()}
```

--------------------------------

### Represent Encoded Text Chunk in Python

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Represents a chunk of text encoded as an array of token IDs.

```python
class EncodedTextChunk(StrictBase):
    tokens: List[int]
```

--------------------------------

### DELETE /checkpoints/{training_run_id}/{checkpoint_id}

Source: https://tinker-docs.thinkingmachines.ai/api-reference/restclient

Deletes an existing checkpoint for a specific training run.

```APIDOC
## DELETE /checkpoints/{training_run_id}/{checkpoint_id}

### Description
Delete an existing checkpoint for a training run. Use this endpoint to remove a specific checkpoint associated with a training run.

### Method
DELETE

### Endpoint
`/checkpoints/{training_run_id}/{checkpoint_id}`

### Parameters
#### Path Parameters
- **training_run_id** (string) - Required - The ID of the training run containing the checkpoint.
- **checkpoint_id** (string) - Required - The ID of the checkpoint to delete.

### Request Example
```python
# Assuming rest_client is initialized
# rest_client.delete_checkpoint("run-id", "checkpoint-to-delete")
# No result is typically returned on successful deletion, or an empty success indicator.
```

### Response
#### Success Response (200 or 204)
*The response for a successful deletion is typically an empty body or a success status code (e.g., 204 No Content). Specific details are not provided in the source text.*

#### Response Example
*An empty response body or a 204 status code.*
```
(No Content)
```
```

--------------------------------

### TensorData Class Definition - Core Structure

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Defines the main TensorData class with basic attributes for storing tensor data, dtype, and shape. Inherits from StrictBase and provides the foundation for tensor data representation.

```python
class TensorData(StrictBase):
    data: Union[List[int], List[float]]
    """Flattened tensor data as array of numbers."""

    dtype: TensorDtype

    shape: Optional[List[int]] = None
    """Optional.

    The shape of the tensor (see PyTorch tensor.shape). The shape of a
    one-dimensional list of length N is `(N,)`. Can usually be inferred if not
    provided, and is generally inferred as a 1D tensor.
    """
```

--------------------------------

### Delete Checkpoint by Tinker Path

Source: https://tinker-docs.thinkingmachines.ai/api-reference/restclient

Deletes a checkpoint referenced by its tinker path. Returns a Future that completes when the deletion is successful. Handles synchronous calls.

```python
def delete_checkpoint_from_tinker_path(
        tinker_path: str) -> ConcurrentFuture[None]:
    """
    Delete a checkpoint referenced by a tinker path.
    """
    pass
```

--------------------------------

### Python Type Alias for LossFnType

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Defines 'LossFnType' as a type alias for a literal string, restricted to 'cross_entropy', 'importance_sampling', or 'ppo'.

```python
LossFnType: TypeAlias = Literal["cross_entropy", "importance_sampling", "ppo"]
```

--------------------------------

### Python Type Alias for LossFnInputs

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Defines 'LossFnInputs' as a type alias for a dictionary mapping string keys to TensorData objects.

```python
LossFnInputs: TypeAlias = Dict[str, TensorData]
```

--------------------------------

### Future Retrieve Request

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Represents a request to retrieve a future result identified by its request ID.

```APIDOC
## FutureRetrieveRequest Objects

```
class FutureRetrieveRequest(StrictBase)
```

### Description

Represents a request to retrieve a future result.

### Parameters

#### Request Body

- **request_id** (string) - Required - The ID of the request to retrieve.
```

--------------------------------

### Define Conversation Messages for Rendering

Source: https://tinker-docs.thinkingmachines.ai/llms-full

This Python code snippet defines a list of messages representing a conversation. This data structure is used as input for the Renderer class in the Tinker library to convert message datatypes into their token representations.

```python
messages =[
    {'role': 'system', 'content': 'Answer concisely; at most one sentence per response'},
    {'role': 'user', 'content': 'What is the longest-lived rodent species?'},
    {'role': 'assistant', 'content': 'The naked mole rat, which can live over 30 years.'},
    {'role': 'user', 'content': 'How do they live so long?'},
    {'role': 'assistant', 'content': 'They evolved multiple protective mechanisms including special hyaluronic acid that prevents cancer, extremely stable proteins, and efficient DNA repair systems that work together to prevent aging.'}
]
```

--------------------------------

### Define APIStatusError Exception

Source: https://tinker-docs.thinkingmachines.ai/api-reference/exceptions

The `APIStatusError` is raised for API responses that return an HTTP status code in the 4xx (client error) or 5xx (server error) range. This exception inherits from `APIError` and serves as a base for specific HTTP status code errors.

```python
class APIStatusError(APIError)

```

--------------------------------

### EncodedTextChunk Object

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Represents a chunk of encoded text as an array of token IDs.

```APIDOC
## EncodedTextChunk Object

### Description
A chunk of encoded text.

### Fields
- **tokens** (list) - Array of token IDs.
```

--------------------------------

### Define Variance Loss Function (Python)

Source: https://tinker-docs.thinkingmachines.ai/losses

Implements a custom loss function that computes the variance of flattened log probabilities across sequences. This function accepts a list of Datum objects and a list of PyTorch log probability tensors, returning the variance as the loss and a metrics dictionary. While demonstrated for educational purposes, it highlights the flexibility of custom loss implementations.

```python
def variance_loss(data: list[Datum], logprobs: list[torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
    flat_logprobs = torch.cat(logprobs)
    variance = torch.var(flat_logprobs)
    return variance, {"variance_loss": variance.item()}
```

--------------------------------

### Define PermissionDeniedError Exception (HTTP 403)

Source: https://tinker-docs.thinkingmachines.ai/api-reference/exceptions

The `PermissionDeniedError` is raised for HTTP 403 errors, indicating that the client lacks the necessary permissions to access the requested resource. This exception inherits from `APIStatusError`.

```python
class PermissionDeniedError(APIStatusError)

```

--------------------------------

### SessionEndEvent Class Definition

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Represents a telemetry event indicating the end of a session. Includes duration, event type, and severity level.

```python
class SessionEndEvent(BaseModel):
    """ISO 8601 duration string"""
    duration: str
    """Telemetry event type"""
    event: str
    """Log severity level"""
    severity: str
```

--------------------------------

### Define ConflictError Exception (HTTP 409)

Source: https://tinker-docs.thinkingmachines.ai/api-reference/exceptions

The `ConflictError` is raised for HTTP 409 errors, signifying that the request conflicts with the current state of the target resource on the API. This exception inherits from `APIStatusError`.

```python
class ConflictError(APIStatusError)

```

--------------------------------

### Define InternalServerError Exception (HTTP 5xx)

Source: https://tinker-docs.thinkingmachines.ai/api-reference/exceptions

The `InternalServerError` is raised for HTTP status codes of 500 or higher, indicating that an unexpected error occurred on the API server. This exception inherits from `APIStatusError`.

```python
class InternalServerError(APIStatusError)

```

--------------------------------

### Define APIConnectionError Exception

Source: https://tinker-docs.thinkingmachines.ai/api-reference/exceptions

The `APIConnectionError` is raised when issues occur during the process of establishing a connection to an API. This exception inherits from `APIError` and is a base for timeout-related connection problems.

```python
class APIConnectionError(APIError)

```

--------------------------------

### Define BadRequestError Exception (HTTP 400)

Source: https://tinker-docs.thinkingmachines.ai/api-reference/exceptions

The `BadRequestError` is raised for HTTP 400 errors, indicating that the request sent to the API was invalid or malformed. This exception inherits from `APIStatusError`.

```python
class BadRequestError(APIStatusError)

```

--------------------------------

### Delete Checkpoint Asynchronously by ID

Source: https://tinker-docs.thinkingmachines.ai/api-reference/restclient

Asynchronously deletes a specific checkpoint for a given training run ID and checkpoint ID. Returns None upon successful deletion. This is the asynchronous counterpart to `delete_checkpoint`.

```python
async def delete_checkpoint_async(training_run_id: types.ModelID,
                                  checkpoint_id: str) -> None:
    """
    Async version of delete_checkpoint.
    """
    pass
```

--------------------------------

### Define UnprocessableEntityError Exception (HTTP 422)

Source: https://tinker-docs.thinkingmachines.ai/api-reference/exceptions

The `UnprocessableEntityError` is raised for HTTP 422 errors, indicating that the request was well-formed but contained semantic errors that prevented processing. This exception inherits from `APIStatusError`.

```python
class UnprocessableEntityError(APIStatusError)

```

--------------------------------

### Define RateLimitError Exception (HTTP 429)

Source: https://tinker-docs.thinkingmachines.ai/api-reference/exceptions

The `RateLimitError` is raised for HTTP 429 errors, indicating that the client has exceeded the allowed number of requests within a given time frame. This exception inherits from `APIStatusError`.

```python
class RateLimitError(APIStatusError)

```

--------------------------------

### ModelInputChunk Union Type with Discriminator

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Type alias defining a discriminated union for model input chunks using Pydantic's PropertyInfo. Supports both encoded text chunks and image asset pointer chunks, enabling flexible multi-modal input handling. The discriminator field enables automatic type resolution during deserialization.

```python
ModelInputChunk: TypeAlias = Annotated[
    Union[EncodedTextChunk, ImageAssetPointerChunk], PropertyInfo(discriminator="type")
]
```

--------------------------------

### StopReason Literal Type for Generation Termination

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Type-safe literal restricting stop reasons to 'length' or 'stop' values. Provides compile-time validation for generation termination conditions. Used across sampling responses to consistently indicate whether generation ended due to token limits or stop sequence detection.

```python
StopReason: TypeAlias = Literal["length", "stop"]
```

--------------------------------

### Delete Checkpoint by ID

Source: https://tinker-docs.thinkingmachines.ai/api-reference/restclient

Deletes a specific checkpoint for a given training run ID and checkpoint ID. Returns a Future that completes when the deletion is successful. Handles synchronous calls.

```python
def delete_checkpoint(training_run_id: types.ModelID,
                      checkpoint_id: str) -> ConcurrentFuture[None]:
    """
    Delete a checkpoint for a training run.
    """
    pass
```

--------------------------------

### Handle Retryable Operations in Python

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Represents a response indicating that a request should be retried, typically due to pending processing. It includes the request ID that is still pending.

```python
class TryAgainResponse(BaseModel):
    request_id: str
```

--------------------------------

### Define RequestFailedError Exception

Source: https://tinker-docs.thinkingmachines.ai/api-reference/exceptions

The `RequestFailedError` is raised when an asynchronous request initiated by Tinker completes in a failed state, regardless of the specific HTTP status or connection issue. This exception inherits from the base `TinkerError`.

```python
class RequestFailedError(TinkerError)

```

--------------------------------

### FutureRetrieveRequest Object Definition (Python)

Source: https://tinker-docs.thinkingmachines.ai/api-reference/types

Represents a request to retrieve information about a future operation using its unique request ID. This object is used for asynchronous data retrieval.

```python
class FutureRetrieveRequest(StrictBase):
    request_id: str
```

--------------------------------

### Define Base TinkerError Exception

Source: https://tinker-docs.thinkingmachines.ai/api-reference/exceptions

The `TinkerError` class serves as the root exception for all errors originating from the Tinker library. It is a subclass of Python's built-in `Exception` class, providing a common base for all Tinker-related error handling.

```python
class TinkerError(Exception)

```

--------------------------------

### Python Type Alias for ModelID

Source: https://tinker-docs.thinkingmachines.ai/llms-full

Defines 'ModelID' as a type alias for a string.

```python
ModelID: TypeAlias = str
```

--------------------------------

### Define Base APIError Exception

Source: https://tinker-docs.thinkingmachines.ai/api-reference/exceptions

The `APIError` class is the base exception for all errors specifically related to API interactions within the Tinker library. It inherits from `TinkerError`, establishing a hierarchy for API-related exceptions.

```python
class APIError(TinkerError)

```

--------------------------------

### Define APITimeoutError Exception

Source: https://tinker-docs.thinkingmachines.ai/api-reference/exceptions

The `APITimeoutError` is raised when an API request exceeds the configured timeout period. This specific connection error inherits from `APIConnectionError`.

```python
class APITimeoutError(APIConnectionError)

```

--------------------------------

### Define APIResponseValidationError Exception

Source: https://tinker-docs.thinkingmachines.ai/api-reference/exceptions

The `APIResponseValidationError` is raised when an API response does not conform to the expected data schema. This exception inherits from `APIError`, indicating an issue with the structure or content of the API's response.

```python
class APIResponseValidationError(APIError)

```

=== COMPLETE CONTENT === This response contains all available snippets from this library. No additional content exists. Do not make further requests.

----------------------------------

# Tinker Cookbook

## Introduction

Tinker Cookbook is a comprehensive library for post-training and fine-tuning large language models (LLMs) using the Tinker training service. It provides production-ready implementations of various post-training algorithms including supervised fine-tuning (SFT), reinforcement learning (RL), preference learning, model distillation, and multi-agent training. The library is designed by Thinking Machines Inc. to offer realistic, practical examples that can be easily customized for research and production use cases.

The project consists of two main components: the Tinker SDK, which handles distributed training via API requests, and the Tinker Cookbook library, which provides common abstractions built on top of Tinker. The cookbook emphasizes low barrier to entry with simple execution, extensibility through custom datasets and evaluators, and science-friendly features like easy experiment sweeps and result analysis. It supports major open-source models including Meta-Llama, Qwen, DeepSeek, and GPT-OSS variants, with flexible LoRA and full fine-tuning capabilities.

## Core Training APIs

### Tinker Service Client Initialization

Initialize the Tinker service client to create training and sampling clients.

```python
import tinker
import os

# Set your API key as an environment variable
os.environ["TINKER_API_KEY"] = "your-api-key-here"

# Create the service client
service_client = tinker.ServiceClient()

# Create a LoRA training client for efficient fine-tuning
training_client = service_client.create_lora_training_client(
    base_model="meta-llama/Llama-3.2-1B",
    rank=32,  # LoRA rank parameter
)

# Alternatively, create from a saved state to resume training
training_client = await service_client.create_training_client_from_state_async(
    state_path="tinker://path/to/checkpoint",
    user_metadata={"experiment": "my-experiment"}
)
```

### Supervised Fine-Tuning Training Loop

Complete example of supervised fine-tuning with dataset loading and evaluation.

```python
import asyncio
import chz
import tinker
from tinker_cookbook.supervised import train
from tinker_cookbook.supervised.data import FromConversationFileBuilder
from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig
from tinker_cookbook.renderers import TrainOnWhat

# Configure the dataset
model_name = "meta-llama/Llama-3.1-8B"
common_config = ChatDatasetBuilderCommonConfig(
    model_name_for_tokenizer=model_name,
    renderer_name="llama3",
    max_length=32768,
    batch_size=128,
    train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES,
)

# Build dataset from JSONL file with conversations
# Expected format: {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
dataset_builder = FromConversationFileBuilder(
    common_config=common_config,
    file_path="example-data/conversations.jsonl"
)

# Create training configuration
config = train.Config(
    log_path="/tmp/tinker-training/supervised",
    model_name=model_name,
    dataset_builder=dataset_builder,
    learning_rate=2e-4,
    lr_schedule="linear",
    num_epochs=1,
    lora_rank=64,
    save_every=20,    # Save checkpoint every 20 steps
    eval_every=10,    # Evaluate every 10 steps
    wandb_project="my-project",  # Optional W&B integration
)

# Run the training loop
asyncio.run(train.main(config))

# Expected output:
# - Checkpoints saved to /tmp/tinker-training/supervised/checkpoints.jsonl
# - Metrics logged to /tmp/tinker-training/supervised/metrics.jsonl
# - Training progress with NLL metrics displayed in console
```

### Reinforcement Learning Training Loop

Complete RL training example with custom environment for math reasoning.

```python
import asyncio
import chz
import tinker
from tinker_cookbook.rl import train
from tinker_cookbook.rl.types import (
    Env, EnvGroupBuilder, RLDataset, Trajectory, Transition, StepResult
)
from tinker_cookbook.completers import TinkerTokenCompleter
from dataclasses import dataclass

# Define a custom environment for math problems
@dataclass
class MathEnv(Env):
    """Environment that rewards correct math answers."""
    problem: str
    answer: str
    renderer: any

    def initial_observation(self):
        # Return the problem as the initial observation
        return self.renderer.build_generation_prompt([
            {"role": "user", "content": self.problem}
        ], role="assistant")

    async def step(self, action) -> StepResult:
        # Parse the model's response
        response_text = self.renderer.tokenizer.decode(action.tokens)

        # Check if answer is correct (simplified)
        is_correct = self.answer.strip() in response_text
        reward = 1.0 if is_correct else 0.0

        return StepResult(
            observation=None,
            reward=reward,
            episode_done=True,
            metrics={"correct": is_correct}
        )

# Define environment group builder
class MathEnvGroupBuilder(EnvGroupBuilder):
    def __init__(self, problems, group_size, renderer):
        self.problems = problems
        self.group_size = group_size
        self.renderer = renderer

    def make_envs(self):
        return [
            MathEnv(p["problem"], p["answer"], self.renderer)
            for p in self.problems[:self.group_size]
        ]

# Create RL dataset
class MathRLDataset(RLDataset):
    def __init__(self, problems, batch_size, group_size, renderer):
        self.problems = problems
        self.batch_size = batch_size
        self.group_size = group_size
        self.renderer = renderer

    def get_batch(self, index):
        start = index * self.batch_size
        batch_problems = self.problems[start:start + self.batch_size]
        return [
            MathEnvGroupBuilder(batch_problems[i:i+self.group_size],
                              self.group_size, self.renderer)
            for i in range(0, len(batch_problems), self.group_size)
        ]

    def __len__(self):
        return len(self.problems) // self.batch_size

# Configure RL training
async def train_rl():
    from tinker_cookbook.recipes.math_rl.math_env import Gsm8kDatasetBuilder

    model_name = "meta-llama/Llama-3.1-8B"
    dataset_builder = Gsm8kDatasetBuilder(
        batch_size=128,
        group_size=16,
        renderer_name="llama3",
        model_name_for_tokenizer=model_name,
    )

    config = train.Config(
        model_name=model_name,
        log_path="/tmp/tinker-training/rl",
        dataset_builder=dataset_builder,
        learning_rate=4e-5,
        max_tokens=256,
        lora_rank=32,
        eval_every=20,
        kl_penalty_coef=0.01,  # Optional KL penalty for stability
    )

    await train.main(config)

asyncio.run(train_rl())

# Expected output:
# - Rollout HTML logs in /tmp/tinker-training/rl/iteration_*.html
# - Reward metrics and advantage statistics
# - Training loss and KL divergence metrics
```

### Basic Forward-Backward and Optimizer Step

Low-level API for manual training loop control.

```python
import asyncio
import tinker
import torch

async def basic_training_loop():
    # Initialize client
    service_client = tinker.ServiceClient()
    training_client = await service_client.create_lora_training_client_async(
        base_model="meta-llama/Llama-3.2-1B",
        rank=32
    )

    # Prepare training data
    tokenizer = training_client.get_tokenizer()
    text = "The capital of France is Paris."
    tokens = torch.tensor(tokenizer.encode(text))
    weights = torch.ones_like(tokens, dtype=torch.float32)

    datum = tinker.Datum(
        model_input=tinker.ModelInput.from_token_ids(tokens.tolist()),
        loss_fn_inputs={"weights": tinker.FloatArray.from_torch(weights)}
    )

    # Submit forward-backward pass
    fwd_bwd_future = await training_client.forward_backward_async(
        [datum],
        loss_fn="cross_entropy"
    )
    fwd_bwd_result = await fwd_bwd_future.result_async()

    # Compute loss
    logprobs = fwd_bwd_result.loss_fn_outputs[0]["logprobs"]
    print(f"Training NLL: {-torch.tensor(logprobs.data).mean().item():.4f}")

    # Submit optimizer step
    adam_params = tinker.AdamParams(
        learning_rate=1e-4,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8
    )
    optim_future = await training_client.optim_step_async(adam_params)
    await optim_future.result_async()

    # Save and create sampling client
    sampling_client = await training_client.save_weights_and_get_sampling_client_async(
        name="my_model"
    )

    # Generate samples
    sample_result = await sampling_client.sample_async(
        prompt=tinker.ModelInput.from_token_ids(tokens[:10].tolist()),
        num_samples=1,
        sampling_params=tinker.SamplingParams(max_tokens=50, temperature=0.7)
    )

    generated_text = tokenizer.decode(sample_result.sequences[0].tokens)
    print(f"Generated: {generated_text}")

asyncio.run(basic_training_loop())
```

## Dataset and Data Processing APIs

### Loading Hugging Face Datasets

Load datasets from Hugging Face Hub with custom transformations.

```python
from tinker_cookbook.supervised.data import SupervisedDatasetFromHFDataset
from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig
from tinker_cookbook.renderers import TrainOnWhat
from datasets import load_dataset

# Configure common settings
common_config = ChatDatasetBuilderCommonConfig(
    model_name_for_tokenizer="meta-llama/Llama-3.1-8B",
    renderer_name="llama3",
    max_length=8192,
    batch_size=64,
    train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES,
)

# Load dataset with custom mapping
def transform_example(example):
    """Transform dataset example to conversation format."""
    return {
        "messages": [
            {"role": "user", "content": example["instruction"]},
            {"role": "assistant", "content": example["response"]}
        ]
    }

# Create dataset builder
dataset_builder = SupervisedDatasetFromHFDataset.make_builder(
    common_config=common_config,
    dataset_path="allenai/tulu-3-sft-mixture",
    dataset_split="train",
    map_fn=transform_example,
    shuffle_seed=42,
)

# Build the dataset
train_dataset, test_dataset = dataset_builder()

# Access batches
batch = train_dataset.get_batch(0)
print(f"Batch size: {len(batch)}")
print(f"First example tokens: {batch[0].model_input.length}")
print(f"Total batches: {len(train_dataset)}")

# Expected output:
# Batch size: 64
# First example tokens: 245
# Total batches: 156
```

### Creating Custom Datasets from Files

Load custom JSONL files with conversation data.

```python
from tinker_cookbook.supervised.data import FromConversationFileBuilder
from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig
from tinker_cookbook.renderers import TrainOnWhat
import json

# Create a sample conversation file
conversations = [
    {
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is machine learning?"},
            {"role": "assistant", "content": "Machine learning is a subset of AI..."}
        ]
    },
    {
        "messages": [
            {"role": "user", "content": "Explain neural networks."},
            {"role": "assistant", "content": "Neural networks are computational models..."}
        ]
    }
]

# Save to file
with open("/tmp/custom_conversations.jsonl", "w") as f:
    for conv in conversations:
        f.write(json.dumps(conv) + "\n")

# Configure and load
common_config = ChatDatasetBuilderCommonConfig(
    model_name_for_tokenizer="Qwen/Qwen3-8B-Base",
    renderer_name="qwen3",
    max_length=4096,
    batch_size=32,
    train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES,
)

dataset_builder = FromConversationFileBuilder(
    common_config=common_config,
    file_path="/tmp/custom_conversations.jsonl",
    test_fraction=0.1,  # 10% for testing
)

train_ds, test_ds = dataset_builder()
print(f"Train size: {len(train_ds)}, Test size: {len(test_ds)}")

# Expected output:
# Train size: 1, Test size: 1
```

### Streaming Large Datasets

Efficiently process large datasets without loading into memory.

```python
from tinker_cookbook.supervised.data import StreamingSupervisedDatasetFromHFDataset
from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig
from tinker_cookbook.renderers import TrainOnWhat

common_config = ChatDatasetBuilderCommonConfig(
    model_name_for_tokenizer="meta-llama/Llama-3.1-8B",
    renderer_name="llama3",
    max_length=8192,
    batch_size=128,
    train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE,
)

# Create streaming dataset
streaming_builder = StreamingSupervisedDatasetFromHFDataset.make_builder(
    common_config=common_config,
    dataset_path="allenai/tulu-3-sft-mixture",
    dataset_split="train",
    buffer_size=10000,  # Buffer for shuffling
    max_samples=50000,  # Limit total samples
)

train_ds, _ = streaming_builder()

# Iterate without loading full dataset
for epoch in range(2):
    train_ds.set_epoch(seed=epoch)
    for batch_idx in range(min(10, len(train_ds))):
        batch = train_ds.get_batch(batch_idx)
        print(f"Epoch {epoch}, Batch {batch_idx}: {len(batch)} examples")
        # Process batch...

# Expected output:
# Epoch 0, Batch 0: 128 examples
# Epoch 0, Batch 1: 128 examples
# ...
```

## Renderer and Message Formatting APIs

### Converting Messages to Training Tokens

Render conversation messages to token sequences with training weights.

```python
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer
import torch

# Get tokenizer and renderer
tokenizer = get_tokenizer("meta-llama/Llama-3.1-8B")
renderer = renderers.get_renderer("llama3", tokenizer)

# Define conversation
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is the capital of France?"},
    {"role": "assistant", "content": "The capital of France is Paris."}
]

# Build supervised training example
tokens, weights = renderer.build_supervised_example(
    messages,
    train_on_what=renderers.TrainOnWhat.ALL_ASSISTANT_MESSAGES
)

print(f"Token sequence length: {len(tokens)}")
print(f"Tokens to train on: {weights.sum().item()}")
print(f"Full text: {tokenizer.decode(tokens.tolist())}")

# Inspect which tokens are trained
for i, (token, weight) in enumerate(zip(tokens[:20], weights[:20])):
    text = tokenizer.decode([token.item()])
    print(f"Token {i}: '{text}' (weight={weight.item()})")

# Expected output:
# Token sequence length: 45
# Tokens to train on: 12
# Full text: <|begin_of_text|><|start_header_id|>system<|end_header_id|>You are a helpful assistant...
# Token 0: '<|begin_of_text|>' (weight=0)
# Token 1: '<|start_header_id|>' (weight=0)
# ...
# Token 35: 'Paris' (weight=1)
```

### Building Generation Prompts

Create prompts for model inference with proper formatting.

```python
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer
import tinker

tokenizer = get_tokenizer("Qwen/Qwen3-8B-Instruct")
renderer = renderers.get_renderer("qwen3", tokenizer)

# Build generation prompt
messages = [
    {"role": "system", "content": "You are a math tutor."},
    {"role": "user", "content": "Solve: 2x + 5 = 13"}
]

model_input = renderer.build_generation_prompt(
    messages,
    role="assistant",
    prefill=None  # Optional prefill for assistant response
)

print(f"Prompt length: {model_input.length} tokens")
print(f"Stop sequences: {renderer.get_stop_sequences()}")

# Use with sampling client
async def generate_response():
    service_client = tinker.ServiceClient()
    sampling_client = service_client.create_sampling_client(
        base_model="Qwen/Qwen3-8B-Instruct"
    )

    result = await sampling_client.sample_async(
        prompt=model_input,
        num_samples=1,
        sampling_params=tinker.SamplingParams(
            max_tokens=256,
            temperature=0.7,
            stop=renderer.get_stop_sequences()
        )
    )

    # Parse response
    response_tokens = result.sequences[0].tokens
    message, success = renderer.parse_response(response_tokens)

    print(f"Success: {success}")
    print(f"Response: {message['content']}")

import asyncio
asyncio.run(generate_response())

# Expected output:
# Prompt length: 28 tokens
# Stop sequences: ['<|im_end|>']
# Success: True
# Response: To solve 2x + 5 = 13, first subtract 5 from both sides...
```

### Custom Training Weight Strategies

Apply different training strategies for multi-turn conversations.

```python
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer
import torch

tokenizer = get_tokenizer("meta-llama/Llama-3.1-8B")
renderer = renderers.get_renderer("llama3", tokenizer)

messages = [
    {"role": "user", "content": "Hello!"},
    {"role": "assistant", "content": "Hi there! How can I help you?"},
    {"role": "user", "content": "What's 2+2?"},
    {"role": "assistant", "content": "2+2 equals 4."}
]

# Strategy 1: Train only on last assistant message
tokens1, weights1 = renderer.build_supervised_example(
    messages,
    train_on_what=renderers.TrainOnWhat.LAST_ASSISTANT_MESSAGE
)
print(f"LAST_ASSISTANT_MESSAGE: {weights1.sum().item()} tokens trained")

# Strategy 2: Train on all assistant messages
tokens2, weights2 = renderer.build_supervised_example(
    messages,
    train_on_what=renderers.TrainOnWhat.ALL_ASSISTANT_MESSAGES
)
print(f"ALL_ASSISTANT_MESSAGES: {weights2.sum().item()} tokens trained")

# Strategy 3: Train on all messages (including user)
tokens3, weights3 = renderer.build_supervised_example(
    messages,
    train_on_what=renderers.TrainOnWhat.ALL_MESSAGES
)
print(f"ALL_MESSAGES: {weights3.sum().item()} tokens trained")

# Strategy 4: Train on all tokens
tokens4, weights4 = renderer.build_supervised_example(
    messages,
    train_on_what=renderers.TrainOnWhat.ALL_TOKENS
)
print(f"ALL_TOKENS: {weights4.sum().item()} tokens trained")

# Expected output:
# LAST_ASSISTANT_MESSAGE: 8 tokens trained
# ALL_ASSISTANT_MESSAGES: 18 tokens trained
# ALL_MESSAGES: 25 tokens trained
# ALL_TOKENS: 52 tokens trained
```

## Checkpoint and Model Management APIs

### Saving and Loading Checkpoints

Manage training checkpoints for resumption and evaluation.

```python
import asyncio
import tinker
from tinker_cookbook import checkpoint_utils

async def checkpoint_workflow():
    # Initialize training client
    service_client = tinker.ServiceClient()
    training_client = await service_client.create_lora_training_client_async(
        base_model="meta-llama/Llama-3.2-1B",
        rank=32
    )

    log_path = "/tmp/tinker-checkpoints"

    # Save checkpoint with both state and weights
    checkpoint_paths = await checkpoint_utils.save_checkpoint_async(
        training_client=training_client,
        name="step_0100",
        log_path=log_path,
        loop_state={"epoch": 0, "batch": 100},
        kind="both"  # "state", "sampler", or "both"
    )

    print(f"State saved to: {checkpoint_paths['state_path']}")
    print(f"Sampler saved to: {checkpoint_paths['sampler_path']}")

    # Load last checkpoint
    resume_info = checkpoint_utils.get_last_checkpoint(log_path)
    if resume_info:
        print(f"Resuming from epoch {resume_info['epoch']}, batch {resume_info['batch']}")

        # Load state into new training client
        training_client_resumed = await service_client.create_training_client_from_state_async(
            resume_info["state_path"]
        )

        # Or create sampling client for inference
        sampling_client = training_client.create_sampling_client(
            resume_info["sampler_path"]
        )

    # List all checkpoints
    checkpoints = checkpoint_utils.load_checkpoints_file(log_path)
    for ckpt in checkpoints:
        print(f"Checkpoint {ckpt['name']}: epoch={ckpt['epoch']}, batch={ckpt['batch']}")

asyncio.run(checkpoint_workflow())

# Expected output:
# State saved to: tinker://workspace-abc123/step_0100_state
# Sampler saved to: tinker://workspace-abc123/step_0100_sampler
# Resuming from epoch 0, batch 100
# Checkpoint step_0100: epoch=0, batch=100
```

### Downloading Model Weights

Download trained model weights to local filesystem.

```python
import asyncio
import tinker

async def download_model():
    service_client = tinker.ServiceClient()
    rest_client = service_client.create_rest_client()

    # Model path from checkpoint
    model_path = "tinker://workspace-abc123/my_model"

    # Download as tar.gz archive
    download_future = rest_client.download_checkpoint_archive_from_tinker_path(
        model_path
    )

    archive_bytes = download_future.result()

    # Save to file
    output_path = "/tmp/my_model.tar.gz"
    with open(output_path, "wb") as f:
        f.write(archive_bytes)

    print(f"Model downloaded to: {output_path}")
    print(f"Size: {len(archive_bytes) / 1024 / 1024:.2f} MB")

    # Extract the archive
    import tarfile
    with tarfile.open(output_path, "r:gz") as tar:
        tar.extractall("/tmp/my_model")
        print(f"Files extracted: {tar.getnames()}")

asyncio.run(download_model())

# Expected output:
# Model downloaded to: /tmp/my_model.tar.gz
# Size: 45.23 MB
# Files extracted: ['adapter_config.json', 'adapter_model.safetensors', 'tokenizer.json', ...]
```

### Model Information and Hyperparameters

Query model metadata and compute recommended hyperparameters.

```python
from tinker_cookbook import model_info, hyperparam_utils

# Get model attributes
model_name = "meta-llama/Llama-3.1-8B"
attrs = model_info.get_model_attributes(model_name)
print(f"Organization: {attrs.organization}")
print(f"Version: {attrs.version_str}")
print(f"Size: {attrs.size_str}")
print(f"Is chat model: {attrs.is_chat}")
print(f"Is vision-language: {attrs.is_vl}")

# Get recommended renderer
renderer_name = model_info.get_recommended_renderer_name(model_name)
print(f"Recommended renderer: {renderer_name}")

# Calculate LoRA parameters
lora_rank = 64
lora_alpha = 128
param_count = hyperparam_utils.get_lora_param_count(
    model_name,
    lora_rank=lora_rank,
    detailed=False,
    include_experts=True
)
print(f"LoRA parameters (rank={lora_rank}): {param_count:,}")

# Get learning rate scaling
lr_scale = hyperparam_utils.get_lora_lr_over_full_finetune_lr(
    model_name,
    lora_alpha=lora_alpha
)
print(f"LR scale factor: {lr_scale:.4f}")

# Get recommended learning rate
lr_lora = hyperparam_utils.get_lr(model_name, is_lora=True)
lr_full = hyperparam_utils.get_lr(model_name, is_lora=False)
print(f"Recommended LoRA LR: {lr_lora:.2e}")
print(f"Recommended full FT LR: {lr_full:.2e}")

# Expected output:
# Organization: meta-llama
# Version: 3.1
# Size: 8B
# Is chat model: False
# Is vision-language: False
# Recommended renderer: llama3
# LoRA parameters (rank=64): 33,554,432
# LR scale factor: 0.0312
# Recommended LoRA LR: 2.00e-04
# Recommended full FT LR: 6.25e-06
```

## Evaluation and Metrics APIs

### Custom Evaluator Implementation

Create custom evaluators for training and sampling clients.

```python
from tinker_cookbook.eval.evaluators import (
    TrainingClientEvaluator, SamplingClientEvaluator, EvaluatorBuilder
)
import tinker
import torch

class CustomNLLEvaluator(TrainingClientEvaluator):
    """Evaluate negative log-likelihood on test set."""

    def __init__(self, test_data):
        self.test_data = test_data

    async def __call__(self, training_client: tinker.TrainingClient) -> dict[str, float]:
        total_nll = 0.0
        total_tokens = 0

        for batch in self.test_data:
            # Forward pass without backward
            result = await training_client.forward_backward_async(
                batch,
                loss_fn="cross_entropy"
            )
            result = await result.result_async()

            # Compute NLL
            for output in result.loss_fn_outputs:
                logprobs = torch.tensor(output["logprobs"].data)
                total_nll += -logprobs.sum().item()
                total_tokens += len(logprobs)

        return {"nll": total_nll / total_tokens}

class CustomAccuracyEvaluator(SamplingClientEvaluator):
    """Evaluate accuracy on multiple choice questions."""

    def __init__(self, questions, answers):
        self.questions = questions
        self.answers = answers

    async def __call__(self, sampling_client: tinker.SamplingClient) -> dict[str, float]:
        correct = 0
        total = len(self.questions)

        for question, answer in zip(self.questions, self.answers):
            result = await sampling_client.sample_async(
                prompt=tinker.ModelInput.from_text(question),
                num_samples=1,
                sampling_params=tinker.SamplingParams(max_tokens=10)
            )

            response = sampling_client.get_tokenizer().decode(
                result.sequences[0].tokens
            )
            if answer.lower() in response.lower():
                correct += 1

        return {
            "accuracy": correct / total,
            "correct": correct,
            "total": total
        }

# Use in training config
test_data = [...]  # Your test batches
questions = ["What is 2+2?", "What is the capital of France?"]
answers = ["4", "Paris"]

evaluator_builders = [
    lambda: CustomNLLEvaluator(test_data),
    lambda: CustomAccuracyEvaluator(questions, answers)
]

# Add to training config
config = train.Config(
    # ... other config ...
    evaluator_builders=evaluator_builders,
    eval_every=10
)
```

### Inspect AI Integration

Use Inspect AI for standard benchmark evaluation.

```python
from tinker_cookbook.eval.inspect_evaluators import InspectEvaluator
from tinker_cookbook.eval.inspect_utils import get_tinker_model_name
import tinker

# Create evaluator for MMLU benchmark
mmlu_evaluator = InspectEvaluator(
    task_name="mmlu",
    model_name_for_inspect=lambda sampling_client: get_tinker_model_name(
        sampling_client
    ),
    max_tokens=256,
    max_samples=100,  # Limit for faster evaluation
)

# Create evaluator for GSM8K
gsm8k_evaluator = InspectEvaluator(
    task_name="gsm8k",
    model_name_for_inspect=lambda sc: get_tinker_model_name(sc),
    max_tokens=512,
)

# Use in training config
config = train.Config(
    # ... other config ...
    evaluator_builders=[
        lambda: mmlu_evaluator,
        lambda: gsm8k_evaluator
    ],
    eval_every=50,  # Expensive, run less frequently
    infrequent_evaluator_builders=[
        lambda: InspectEvaluator("gpqa", lambda sc: get_tinker_model_name(sc), 256)
    ],
    infrequent_eval_every=200,
)

# Run standalone evaluation
async def run_eval():
    service_client = tinker.ServiceClient()
    sampling_client = service_client.create_sampling_client(
        base_model="meta-llama/Llama-3.1-8B-Instruct"
    )

    metrics = await mmlu_evaluator(sampling_client)
    print(f"MMLU Accuracy: {metrics['accuracy']:.2%}")

import asyncio
asyncio.run(run_eval())

# Expected output:
# MMLU Accuracy: 67.42%
```

### Computing Training Metrics

Track detailed metrics during training loops.

```python
from tinker_cookbook.rl.metrics import (
    compute_kl_sample_train,
    compute_post_kl,
    compute_sampling_client_metrics
)
from tinker_cookbook.rl.metric_util import compute_trajectory_metrics
import torch

# KL divergence between sampling and training policies
data_D = [...]  # Training data with logprobs
training_logprobs_D = [torch.tensor([...]), ...]  # From forward pass

kl_metrics = compute_kl_sample_train(data_D, training_logprobs_D)
print(f"KL(sample||train): {kl_metrics['kl/sample_train/mean']:.4f}")
print(f"KL std: {kl_metrics['kl/sample_train/std']:.4f}")

# Trajectory-level metrics for RL
trajectory_groups = [...]  # From rollouts
taglist = [["math"], ["math"], ["reasoning"]]  # Tags for grouping

traj_metrics = compute_trajectory_metrics(trajectory_groups, taglist)
print(f"Mean reward: {traj_metrics['reward/mean']:.3f}")
print(f"Reward std: {traj_metrics['reward/std']:.3f}")
print(f"Episode length: {traj_metrics['episode_length/mean']:.1f}")

# Group metrics by tag
for tag in ["math", "reasoning"]:
    if f"reward/mean/{tag}" in traj_metrics:
        print(f"Reward ({tag}): {traj_metrics[f'reward/mean/{tag}']:.3f}")

# Expected output:
# KL(sample||train): 0.0234
# KL std: 0.0156
# Mean reward: 0.623
# Reward std: 0.412
# Episode length: 128.3
# Reward (math): 0.587
# Reward (reasoning): 0.701
```

## Advanced RL Environment APIs

### Custom RL Environment Definition

Create custom environments for reinforcement learning tasks.

```python
from tinker_cookbook.rl.types import (
    Env, EnvGroupBuilder, StepResult, Observation, Action, Trajectory
)
from tinker_cookbook.completers import TokenCompleter
from dataclasses import dataclass
import tinker

@dataclass
class QuestionAnswerEnv(Env):
    """Simple Q&A environment with correctness rewards."""

    question: str
    correct_answer: str
    renderer: any

    def initial_observation(self) -> Observation:
        """Return the question as initial observation."""
        return self.renderer.build_generation_prompt(
            [{"role": "user", "content": self.question}],
            role="assistant"
        )

    async def step(self, action: Action) -> StepResult:
        """Check if the answer is correct and return reward."""
        # Decode the model's response
        response_text = self.renderer.tokenizer.decode(action.tokens)

        # Simple exact match for demonstration
        is_correct = self.correct_answer.lower() in response_text.lower()

        # Compute reward
        reward = 1.0 if is_correct else 0.0

        # Additional metrics
        metrics = {
            "correct": is_correct,
            "response_length": len(action.tokens),
            "has_number": any(c.isdigit() for c in response_text)
        }

        return StepResult(
            observation=None,  # Episode is done
            reward=reward,
            episode_done=True,
            metrics=metrics
        )

@dataclass
class QAEnvGroupBuilder(EnvGroupBuilder):
    """Builder that creates groups of Q&A environments."""

    qa_pairs: list[tuple[str, str]]
    renderer: any

    def make_envs(self) -> list[Env]:
        """Create one environment per Q&A pair."""
        return [
            QuestionAnswerEnv(q, a, self.renderer)
            for q, a in self.qa_pairs
        ]

    def compute_group_rewards(
        self, trajectories: list[Trajectory]
    ) -> tuple[list[float], dict]:
        """Optional: compute group-level rewards for variance reduction."""
        # Simple average as group reward
        individual_rewards = [sum(t.transitions[0].reward for t in trajectories)]
        group_metrics = {"group_accuracy": sum(individual_rewards) / len(trajectories)}
        return [0.0] * len(trajectories), group_metrics

    def logging_tags(self) -> list[str]:
        """Tags for metrics grouping."""
        return ["qa_task"]

# Usage in RL training
from tinker_cookbook.rl.rollouts import do_group_rollout
from tinker_cookbook.completers import TinkerTokenCompleter

async def run_qa_rollout():
    # Setup
    service_client = tinker.ServiceClient()
    sampling_client = service_client.create_sampling_client(
        base_model="meta-llama/Llama-3.1-8B"
    )

    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer
    tokenizer = get_tokenizer("meta-llama/Llama-3.1-8B")
    renderer = renderers.get_renderer("llama3", tokenizer)

    # Create environment group
    qa_pairs = [
        ("What is 2+2?", "4"),
        ("What is the capital of France?", "Paris"),
        ("What year was Python created?", "1991")
    ]
    env_group = QAEnvGroupBuilder(qa_pairs, renderer)

    # Create policy
    policy = TinkerTokenCompleter(sampling_client, max_tokens=64)

    # Run rollout
    trajectory_group = await do_group_rollout(env_group, policy)

    # Analyze results
    rewards = trajectory_group.get_total_rewards()
    print(f"Rewards: {rewards}")
    print(f"Mean accuracy: {sum(rewards) / len(rewards):.2%}")

    for i, traj in enumerate(trajectory_group.trajectories_G):
        print(f"\nQ{i+1}: {qa_pairs[i][0]}")
        print(f"Reward: {traj.transitions[0].reward}")
        print(f"Metrics: {traj.transitions[0].metrics}")

import asyncio
asyncio.run(run_qa_rollout())

# Expected output:
# Rewards: [1.0, 1.0, 0.0]
# Mean accuracy: 66.67%
#
# Q1: What is 2+2?
# Reward: 1.0
# Metrics: {'correct': True, 'response_length': 12, 'has_number': True}
# ...
```

### Multi-Step RL Environment

Environment with multiple interaction steps per episode.

```python
from tinker_cookbook.rl.types import Env, StepResult, Action
from dataclasses import dataclass, field
import tinker

@dataclass
class NumberGuessingEnv(Env):
    """Multi-step environment where model guesses a number."""

    target_number: int
    max_guesses: int = 5
    renderer: any = None
    guesses_made: int = field(default=0, init=False)
    history: list[str] = field(default_factory=list, init=False)

    def initial_observation(self):
        """Start the game."""
        prompt = f"I'm thinking of a number between 1 and 100. You have {self.max_guesses} guesses."
        self.history.append(prompt)

        return self.renderer.build_generation_prompt(
            [{"role": "system", "content": prompt}],
            role="assistant"
        )

    async def step(self, action: Action) -> StepResult:
        """Process a guess."""
        self.guesses_made += 1

        # Parse guess from action
        response = self.renderer.tokenizer.decode(action.tokens)
        guess = self._extract_number(response)

        # Compute reward and feedback
        if guess == self.target_number:
            reward = 1.0
            feedback = f"Correct! The number was {self.target_number}."
            done = True
        elif self.guesses_made >= self.max_guesses:
            reward = -0.5
            feedback = f"Out of guesses. The number was {self.target_number}."
            done = True
        else:
            reward = -0.1  # Small penalty per guess
            hint = "higher" if guess < self.target_number else "lower"
            feedback = f"Wrong. Try {hint}. Guesses left: {self.max_guesses - self.guesses_made}"
            done = False

        self.history.append(f"You: {response}")
        self.history.append(f"Game: {feedback}")

        # Build next observation if not done
        next_obs = None
        if not done:
            messages = [{"role": "user", "content": "\n".join(self.history)}]
            next_obs = self.renderer.build_generation_prompt(messages, role="assistant")

        metrics = {
            "guesses_made": self.guesses_made,
            "guess_value": guess,
            "guess_error": abs(guess - self.target_number)
        }

        return StepResult(
            observation=next_obs,
            reward=reward,
            episode_done=done,
            metrics=metrics
        )

    def _extract_number(self, text: str) -> int:
        """Extract number from text."""
        import re
        numbers = re.findall(r'\d+', text)
        return int(numbers[0]) if numbers else 50  # Default guess

# Usage
async def play_game():
    from tinker_cookbook.rl.rollouts import do_single_rollout
    from tinker_cookbook.completers import TinkerTokenCompleter
    import random

    service_client = tinker.ServiceClient()
    sampling_client = service_client.create_sampling_client(
        base_model="meta-llama/Llama-3.1-8B-Instruct"
    )

    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer
    renderer = get_renderer("llama3", get_tokenizer("meta-llama/Llama-3.1-8B-Instruct"))

    env = NumberGuessingEnv(
        target_number=random.randint(1, 100),
        max_guesses=5,
        renderer=renderer
    )

    policy = TinkerTokenCompleter(sampling_client, max_tokens=32)
    trajectory = await do_single_rollout(env, policy)

    total_reward = sum(t.reward for t in trajectory.transitions)
    print(f"Game finished in {len(trajectory.transitions)} steps")
    print(f"Total reward: {total_reward:.2f}")
    print(f"Final guess error: {trajectory.transitions[-1].metrics['guess_error']}")

import asyncio
asyncio.run(play_game())

# Expected output:
# Game finished in 4 steps
# Total reward: 0.70
# Final guess error: 0
```

## Utility and Logging APIs

### Structured HTML Logging

Create hierarchical HTML logs for visualizing training runs.

```python
from tinker_cookbook.utils import logtree
import os

# Initialize trace
log_path = "/tmp/training_log.html"
with logtree.init_trace("Training Run", path=log_path):

    # Log text
    logtree.log_text("Starting training...")

    # Nested scopes
    with logtree.scope_header("Data Loading"):
        logtree.log_text("Loading dataset from HuggingFace")
        logtree.log_dict({"dataset": "tulu-3", "split": "train", "size": 50000})

    # Log tables
    with logtree.scope_header("Training Loop"):
        metrics = [
            {"step": 0, "loss": 2.34, "lr": 1e-4},
            {"step": 10, "loss": 1.98, "lr": 9.5e-5},
            {"step": 20, "loss": 1.67, "lr": 9e-5},
        ]
        logtree.table(metrics, title="Training Metrics")

        # Nested iteration logs
        for epoch in range(2):
            with logtree.scope_header(f"Epoch {epoch}"):
                logtree.log_text(f"Processing {100} batches")

                # Log samples
                with logtree.scope_header("Sample Predictions"):
                    logtree.log_dict({
                        "input": "What is AI?",
                        "prediction": "AI is artificial intelligence...",
                        "confidence": 0.89
                    })

print(f"Log saved to: {log_path}")
print("Open in browser to view hierarchical visualization")

# Expected output:
# Log saved to: /tmp/training_log.html
# Open in browser to view hierarchical visualization
```

### Learning Rate Scheduling

Apply various learning rate schedules during training.

```python
from tinker_cookbook.utils.lr_scheduling import compute_schedule_lr_multiplier

base_lr = 1e-4
total_steps = 1000

# Test different schedules
schedules = ["linear", "cosine", "exponential", "constant"]

for schedule in schedules:
    print(f"\n{schedule.upper()} schedule:")
    for step in [0, 250, 500, 750, 1000]:
        multiplier = compute_schedule_lr_multiplier(schedule, step, total_steps)
        current_lr = base_lr * multiplier
        print(f"  Step {step:4d}: LR = {current_lr:.6f} (mult={multiplier:.4f})")

# Expected output:
# LINEAR schedule:
#   Step    0: LR = 0.000100 (mult=1.0000)
#   Step  250: LR = 0.000075 (mult=0.7500)
#   Step  500: LR = 0.000050 (mult=0.5000)
#   Step  750: LR = 0.000025 (mult=0.2500)
#   Step 1000: LR = 0.000000 (mult=0.0000)
#
# COSINE schedule:
#   Step    0: LR = 0.000100 (mult=1.0000)
#   Step  250: LR = 0.000085 (mult=0.8536)
#   Step  500: LR = 0.000050 (mult=0.5000)
#   Step  750: LR = 0.000015 (mult=0.1464)
#   Step 1000: LR = 0.000000 (mult=0.0000)
```

### Weights & Biases Integration

Configure experiment tracking with W&B.

```python
from tinker_cookbook.utils import ml_log
from tinker_cookbook.supervised import train
import os

# Configure W&B
os.environ["WANDB_API_KEY"] = "your-wandb-key"

# Setup logging
ml_logger = ml_log.setup_logging(
    log_dir="/tmp/experiment",
    wandb_project="tinker-experiments",
    wandb_name="llama-3.1-8b-sft",
    config={
        "model": "meta-llama/Llama-3.1-8B",
        "lr": 2e-4,
        "batch_size": 128
    },
    do_configure_logging_module=True
)

# Log metrics during training
for step in range(100):
    metrics = {
        "train/loss": 2.0 - step * 0.01,
        "train/accuracy": 0.5 + step * 0.004,
        "learning_rate": 2e-4 * (1 - step / 100)
    }
    ml_logger.log_metrics(metrics, step=step)

# Get W&B URL
wandb_url = ml_logger.get_logger_url()
print(f"View experiment: {wandb_url}")

# Close logger
ml_logger.close()

# Expected output:
# View experiment: https://wandb.ai/username/tinker-experiments/runs/abc123
```

## Use Cases and Integration Patterns

The Tinker Cookbook library is designed for diverse post-training workflows, from simple supervised fine-tuning to complex reinforcement learning pipelines. The most common use case is supervised fine-tuning on conversational datasets, where researchers load Hugging Face datasets or custom JSONL files, configure a chat renderer, and run the training loop with automatic checkpointing and evaluation. For reinforcement learning applications, users implement custom environments by extending the `Env` base class, define reward functions based on task-specific success criteria, and leverage group rewards for variance reduction. The library excels at iterative experimentation through its configuration-as-code approach using the `chz` library, enabling rapid hyperparameter sweeps and ablation studies.

Integration patterns emphasize modularity and composability. Users typically start with minimal examples (`sl_basic.py`, `rl_basic.py`) to understand core concepts, then extend with custom components like dataset builders, evaluators, and renderers. The async/await architecture enables efficient pipelining of training operations, overlapping forward-backward passes with optimizer steps to maximize GPU utilization. For production deployments, the checkpoint management system provides robust resumption capabilities, while the Weights & Biases integration offers comprehensive experiment tracking. Advanced workflows combine multiple techniques: preference learning pipelines chain SFT, reward model training, and RL stages; distillation recipes leverage both off-policy data collection and on-policy refinement; multi-agent scenarios utilize group rewards to optimize interactions between models. The structured logging system with HTML visualization makes debugging RL rollouts straightforward, while Inspect AI integration provides standardized benchmark evaluation across MMLU, GSM8K, GPQA, and other popular datasets.
