// Apply the same per-turn wording as Strata's ask.py. This hook only affects
// the outgoing request. User input, older turns and the system prompt stay intact.
const modelID = "qwen4-35b-a3b-gsq-rco-iq2_s"
const speed = "Keep your private reasoning as short as possible. Follow the original answer instructions exactly."
const precise = "Think precisely. Follow the original answer instructions exactly."

export default {
  id: "local-qwen-reasoning-profiles",
  async setup(ctx) {
    await ctx.session.hook("context", async ({model, messages}) => {
      if (model.providerID !== "strata" || model.id !== modelID) return
      const variant = model.variant ?? "speed"
      if (!["speed", "default", "deep", "precise"].includes(variant)) return

      const index = messages.findLastIndex(message => message.role === "user")
      if (index < 0) return
      const user = messages[index]
      const content = user.content.slice()
      const part = content.findLastIndex(piece => piece.type === "text" &&
        piece.text.trim() && !piece.text.trimStart().startsWith("<system-update>"))
      if (part < 0) return
      const text = content[part].text
      if (text.trimEnd().endsWith(speed) || text.trimEnd().endsWith(precise)) return
      const suffix = variant === "precise" ? precise : speed
      content[part] = {...content[part], text: text + "\n" + suffix}
      messages[index] = {...user, content}
    }, {providerID: "strata"})
  }
}
