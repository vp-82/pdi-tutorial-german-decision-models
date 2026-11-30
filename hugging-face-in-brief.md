# Hugging Face in brief

Hugging Face is a company and its platform for machine learning. The centre of the platform is
the Hub at [huggingface.co](https://huggingface.co), where people and companies publish models,
datasets and apps. The Hub holds more than three million models. Around the Hub, Hugging Face
rents out compute and maintains open-source libraries.

This page is a reference, and no chapter requires it. For each service it names the chapter in
which you first use it.

## The map

```mermaid
flowchart TB
    subgraph HUB["stored on the Hub"]
        M[("model repos")]
        D[("dataset repos")]
    end
    C["your computer<br/>hf, scripts, notebooks"]
    subgraph RUN["runs at Hugging Face or at a provider"]
        P["Inference Providers<br/>paid per request"]
        J["Jobs<br/>paid per minute"]
        E["Inference Endpoints<br/>paid per minute"]
        S["Spaces<br/>an app with a page"]
    end
    M -->|"a model, chapter 1"| C
    C -->|"your dataset, chapter 2"| D
    C -->|"asks, chapters 0, 3, 4"| P
    C -->|"starts, chapters 0, 3, 4"| J
    D -->|"court cases"| J
    J -->|"answers, chapter 4"| D
    M -->|"models"| J
    M -.->|"chapter 6"| E
    M -.->|"chapter 6"| S
```

A dotted arrow belongs to a chapter that is planned and not written yet.

## What is stored: the Hub

A model, a dataset or an app on [the Hub](https://huggingface.co/docs/hub/index) is a
[repo](https://huggingface.co/docs/hub/repositories): a git repository with files, a history and
a page in the browser. Storage for public repos is free, within the [storage
limits](https://huggingface.co/docs/hub/storage-limits).

| Kind of repo | What it holds | In this tutorial |
| --- | --- | --- |
| [Model repo](https://huggingface.co/docs/hub/models) | The weights of a model and its model card, with tags to search by | [Chapter 1](01-explore-the-hub.md). Chapter 5, planned |
| [Dataset repo](https://huggingface.co/docs/hub/datasets) | Data files and a dataset card. The [dataset viewer](https://huggingface.co/docs/hub/data-studio) shows the rows in the browser, on the tab "Data Studio" | [Chapter 2](02-publish-the-dataset.md) and [chapter 4](04-accuracy-and-calibration.md) |

A Space is the third kind of repo. It stands in the next table, because Hugging Face also runs
its code.

## Where a model runs

| Where | What it is | How you pay | In this tutorial |
| --- | --- | --- | --- |
| Your computer | The model is downloaded from the Hub and runs in Python | Nothing | [Chapter 1](01-explore-the-hub.md) |
| [Jobs](https://huggingface.co/docs/hub/jobs-overview) | One run of a script on rented hardware. Hugging Face stops the machine when the script ends | Per minute, from your credits. [Prices](https://huggingface.co/docs/hub/jobs-pricing) | [Chapter 0](00-teaser.md), then chapters 3 and 4 |
| [Inference Providers](https://huggingface.co/docs/inference-providers/index) | One address and one access token for models that partner companies serve | Per request, at the price of the provider. [Prices](https://huggingface.co/docs/inference-providers/pricing) | [Chapter 0](00-teaser.md), then chapters 3 and 4: the hosted LLM |
| [Inference Endpoints](https://huggingface.co/docs/inference-endpoints/index) | A model from the Hub on a machine of its own, with a fixed address | Per minute while it runs. A paused endpoint costs nothing. [Prices](https://huggingface.co/docs/inference-endpoints/pricing) | Chapter 6, planned |
| [Spaces](https://huggingface.co/docs/hub/spaces-overview) | An app with a page on the Hub, for example a demo of a model | A static Space is free. A Space that runs code needs a paid plan such as PRO, except on ZeroGPU. Stronger hardware is paid per hour | Chapter 6, planned |

Jobs and Inference Endpoints are both paid per minute. A Job ends with its script. An endpoint
keeps running between requests, until you pause it or it scales to zero.

## What you install

The libraries are open source and cost nothing.

| Tool | What it does | In this tutorial |
| --- | --- | --- |
| [`hf`](https://huggingface.co/docs/huggingface_hub/guides/cli) | The command line tool. It logs in, starts Jobs and shows their logs | From [step 1 of chapter 0](00-teaser.md#1-set-up-the-account-and-the-command-line-tool) on |
| [huggingface_hub](https://huggingface.co/docs/huggingface_hub) | The Python library behind `hf`. It talks to the Hub and to Inference Providers | The scripts that ask the hosted LLM |
| [Transformers](https://huggingface.co/docs/transformers) | Loads a model and runs it. Its `decision` pipeline returns a probability for every allowed answer | The scripts that run a model |
| [Datasets](https://huggingface.co/docs/datasets) | Loads, builds and publishes datasets | [Chapter 2](02-publish-the-dataset.md), and every script that reads court cases |

## Your account

| Thing | What it is | In this tutorial |
| --- | --- | --- |
| [Access token](https://huggingface.co/docs/hub/security-tokens) | The secret that lets `hf` and the scripts act under your account | [Step 1 of chapter 0](00-teaser.md#1-set-up-the-account-and-the-command-line-tool) |
| [Credits](https://huggingface.co/docs/hub/billing) | Prepaid money on your account. Jobs and requests to Inference Providers are paid from it | The same step |
| [PRO](https://huggingface.co/pricing) | A paid subscription with monthly credits and higher limits | Optional for chapters 0 to 4 |

## Not in this tutorial yet

| Service | What it is |
| --- | --- |
| [Storage Buckets](https://huggingface.co/docs/hub/storage-buckets) | Storage without versions, for files that change often, such as checkpoints |
| [A model served from a Job](https://huggingface.co/docs/hub/jobs-serving) | A Job with an open port that answers requests while it runs |
| [ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu) | Shared GPUs for Spaces. An app gets one only while it computes |
| [Organizations](https://huggingface.co/docs/hub/organizations) | A shared account for a group of users and their repos, with the paid plans Team and Enterprise |
| [Tools for coding agents](https://huggingface.co/docs/hub/agents) | An MCP server and skills that connect a coding agent to the Hub |
| [More libraries](https://huggingface.co/docs) | Among them are Diffusers for image generation, PEFT and TRL for training, and Gradio for apps |

Prices, plans and limits were read on the linked pages on 30 November 2026. The pages have the
current state.
