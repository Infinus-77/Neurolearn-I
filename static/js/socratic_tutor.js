/**
 * NeuroLearn AI — Socratic Tutor drawer
 * RAG-grounded chat mounted on the learn page. Answers are restricted to the
 * learner's own uploaded material and every response shows source badges.
 */
class SocraticTutor {
    constructor(options = {}) {
        this.chapterId = options.chapterId || window.chapterId || document.querySelector('.learn-page')?.dataset.chapterId;
        this.topicId = options.topicId || window.topicId || document.querySelector('.learn-page')?.dataset.topicId;
        this.mount = options.mount || document.getElementById('socratic-tutor-root');
        this.isOpen = false;
        this.busy = false;
        this.messages = [];
        this.init();
    }

    init() {
        if (!this.mount || this.mount.dataset.ready === '1') return;
        this.mount.dataset.ready = '1';
        this.mount.innerHTML = `
            <button id="tutor-fab" type="button" aria-label="Open Socratic tutor"
                style="position:fixed;right:22px;bottom:22px;z-index:1200;width:58px;height:58px;border-radius:50%;
                border:none;cursor:pointer;color:#fff;font-size:24px;background:linear-gradient(135deg,#6C63FF,#4ECDC4);
                box-shadow:0 10px 30px rgba(108,99,255,.35);">💬</button>
            <aside id="tutor-drawer" aria-label="Socratic tutor" aria-hidden="true"
                style="position:fixed;right:18px;bottom:92px;z-index:1199;width:min(390px,calc(100vw - 28px));
                max-height:min(640px,calc(100vh - 120px));display:none;flex-direction:column;background:#fff;
                border:1px solid #E2E8F0;border-radius:22px;overflow:hidden;box-shadow:0 24px 60px rgba(15,23,42,.22);">
                <header style="padding:14px 16px;background:linear-gradient(135deg,#F8FAFC,#EEF2FF);border-bottom:1px solid #E2E8F0;display:flex;align-items:center;gap:10px;">
                    <div style="width:36px;height:36px;border-radius:12px;background:#EEF2FF;display:flex;align-items:center;justify-content:center;font-size:18px;">🦉</div>
                    <div style="flex:1;min-width:0;">
                        <div style="font-weight:900;color:#1E293B;font-size:14px;">Socratic Tutor</div>
                        <div style="font-size:11px;color:#64748B;">Answers from your uploaded sources</div>
                    </div>
                    <button id="tutor-close" type="button" aria-label="Close tutor"
                        style="border:none;background:#fff;border-radius:10px;width:30px;height:30px;cursor:pointer;color:#64748B;font-size:16px;">✕</button>
                </header>
                <div id="tutor-messages" role="log" aria-live="polite"
                    style="padding:14px;overflow-y:auto;flex:1;display:flex;flex-direction:column;gap:10px;background:#F8FAFC;min-height:180px;">
                    <div style="font-size:12px;color:#64748B;line-height:1.5;background:#fff;border:1px solid #E2E8F0;border-radius:14px;padding:10px 12px;">
                        Ask me anything about this lesson. I will only use your uploaded material and I will show the source.
                    </div>
                </div>
                <div id="tutor-quick" style="display:flex;gap:6px;flex-wrap:wrap;padding:0 12px 8px;background:#F8FAFC;"></div>
                <form id="tutor-form" style="display:flex;gap:8px;padding:12px;border-top:1px solid #E2E8F0;background:#fff;">
                    <input id="tutor-input" type="text" autocomplete="off" placeholder="Ask about this chapter…"
                        aria-label="Tutor question"
                        style="flex:1;min-width:0;border:1px solid #CBD5E1;border-radius:12px;padding:10px 12px;font-size:13px;outline:none;color:#0F172A;">
                    <button id="tutor-send" type="submit"
                        style="border:none;border-radius:12px;padding:0 16px;font-weight:900;color:#fff;cursor:pointer;background:#6C63FF;">Send</button>
                </form>
            </aside>
        `;

        this.fab = document.getElementById('tutor-fab');
        this.drawer = document.getElementById('tutor-drawer');
        this.messagesEl = document.getElementById('tutor-messages');
        this.inputEl = document.getElementById('tutor-input');
        this.formEl = document.getElementById('tutor-form');
        this.quickEl = document.getElementById('tutor-quick');

        this.fab.addEventListener('click', () => this.togglePanel());
        document.getElementById('tutor-close').addEventListener('click', () => this.close());
        this.formEl.addEventListener('submit', (event) => {
            event.preventDefault();
            const question = this.inputEl.value.trim();
            if (question) this.sendMessage(question);
        });

        const quickPrompts = ['Explain this simply', 'Give me an example', 'Why does this matter?'];
        quickPrompts.forEach((prompt) => {
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.textContent = prompt;
            btn.style.cssText = 'border:1px solid #DDD6FE;background:#F5F3FF;color:#5B21B6;border-radius:999px;padding:5px 9px;font-size:11px;font-weight:700;cursor:pointer;';
            btn.addEventListener('click', () => this.sendMessage(prompt));
            this.quickEl.appendChild(btn);
        });
    }

    togglePanel() {
        if (this.isOpen) this.close();
        else this.open();
    }

    open() {
        if (!this.drawer) return;
        this.isOpen = true;
        this.drawer.style.display = 'flex';
        this.drawer.setAttribute('aria-hidden', 'false');
        setTimeout(() => this.inputEl?.focus(), 50);
    }

    close() {
        if (!this.drawer) return;
        this.isOpen = false;
        this.drawer.style.display = 'none';
        this.drawer.setAttribute('aria-hidden', 'true');
    }

    _addBubble(text, role) {
        const bubble = document.createElement('div');
        const isUser = role === 'user';
        bubble.style.cssText = `align-self:${isUser ? 'flex-end' : 'flex-start'};max-width:88%;padding:10px 12px;border-radius:14px;font-size:13px;line-height:1.5;white-space:pre-wrap;word-break:break-word;` +
            (isUser
                ? 'background:#6C63FF;color:#fff;border-bottom-right-radius:4px;'
                : 'background:#fff;color:#1E293B;border:1px solid #E2E8F0;border-bottom-left-radius:4px;');
        bubble.textContent = text;
        this.messagesEl.appendChild(bubble);
        this.messagesEl.scrollTop = this.messagesEl.scrollHeight;
        return bubble;
    }

    _addCitations(parent, citations) {
        if (!citations || !citations.length) return;
        const row = document.createElement('div');
        row.style.cssText = 'display:flex;flex-wrap:wrap;gap:5px;margin-top:8px;';
        citations.forEach((citation) => {
            const badge = document.createElement('span');
            badge.textContent = `📄 ${citation}`;
            badge.title = citation;
            badge.style.cssText = 'font-size:10px;font-weight:800;color:#0369A1;background:#E0F2FE;border:1px solid #BAE6FD;border-radius:999px;padding:3px 7px;max-width:100%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;';
            row.appendChild(badge);
        });
        parent.appendChild(row);
        this.messagesEl.scrollTop = this.messagesEl.scrollHeight;
    }

    async sendMessage(question) {
        if (this.busy) return;
        this.busy = true;
        this.inputEl.value = '';
        this._addBubble(question, 'user');
        const thinking = this._addBubble('Thinking…', 'tutor');

        try {
            const response = await fetch('/api/ask-tutor', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    question,
                    chapter_id: this.chapterId,
                    topic_id: this.topicId
                })
            });
            const data = await response.json();
            thinking.remove();
            if (!response.ok || !data.success) {
                this._addBubble(data.error || 'The tutor could not answer that right now.', 'tutor');
                return;
            }
            const answerBubble = this._addBubble(data.answer || 'I could not find that in this chapter.', 'tutor');
            this._addCitations(answerBubble, data.citations || []);
        } catch (error) {
            thinking.remove();
            this._addBubble('I could not reach the tutor. Please try again.', 'tutor');
        } finally {
            this.busy = false;
            this.inputEl.focus();
        }
    }
}

window.SocraticTutor = SocraticTutor;
document.addEventListener('DOMContentLoaded', () => {
    if (document.getElementById('socratic-tutor-root')) {
        window.socraticTutor = new SocraticTutor(window.NEURO_TUTOR_OPTIONS || {});
    }
});
