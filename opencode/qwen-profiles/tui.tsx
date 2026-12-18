import { Plugin } from "@opencode/plugin/tui"
import { Show } from "solid-js"

const modelID = "qwen4-35b-a3b-gsq-rco-iq2_s"

export default Plugin.define({
  id: "local-qwen-reasoning-profiles",
  setup(ctx) {
    const model = ctx.ui.model
    const available = () => {
      const current = model.current()
      if (current?.providerID !== "strata" || current.modelID !== modelID) return false
      const ids = model.variant.list()
      return ids.includes("speed") && ids.includes("deep")
    }
    const choice = (id: string, label: string) => {
      const active = () => (model.current()?.variant ?? "speed") === id
      return (
        <text
          fg={active() ? ctx.theme.text.base : ctx.theme.text.muted}
          onMouseDown={(event) => {
            if (event.button !== 0 || !available()) return
            event.stopPropagation()
            model.variant.set(id)
          }}
        >
          {active() ? "● " : "○ "}{label}
        </text>
      )
    }
    return ctx.ui.slot({
      append: "prompt.footer.status",
      render: () => (
        <Show when={available()}>
          <box flexDirection="row" gap={2}>
            {choice("speed", "Speed 1,024")}
            {choice("deep", "Deep 3,072")}
          </box>
        </Show>
      ),
    })
  },
})
