# GLM-5.3 chat template

For GLM-5.3 checkpoints whose template always opens `<think>`, pass the
absolute path of `glm53-chat-template-nothink.jinja` to SGLang with
`--chat-template`. In a disaggregated deployment, use the same template on
both workers. This is an opt-in override and does not modify the checkpoint.

The template accepts `chat_template_kwargs.thinking=false`,
`chat_template_kwargs.enable_thinking=false`, or `reasoning_effort="none"`.
These requests start generation after an empty, closed reasoning block.
Default and enabled-thinking requests retain the original template behavior.
If explicit switches disagree, an explicit off wins. The Kunlun GLM-5.3
reasoning hook recognizes this opt-in template and starts the response parser
outside the reasoning block for the same requests (JSON and SSE).
