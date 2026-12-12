(function (global) {
    function escapeHtml(str) {
        return String(str || '')
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#39;');
    }

    function formatInlineBold(text) {
        return escapeHtml(text).replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
    }

    function renderStructuredResponse(data) {
        let html = '<div class="ai-structured">';
        if (data.title) {
            html += '<div class="ai-struct-title">' + formatInlineBold(data.title) + '</div>';
        }
        if (data.summary) {
            html += '<p class="ai-struct-summary">' + formatInlineBold(data.summary) + '</p>';
        }
        if (Array.isArray(data.sections) && data.sections.length) {
            html += '<div class="ai-struct-grid">';
            data.sections.forEach(function (sec) {
                if (!sec || !Array.isArray(sec.items) || !sec.items.length) return;
                const styleName = ['info', 'warning', 'steps', 'qa'].includes(sec.style) ? sec.style : 'info';
                html += '<div class="ai-sec-card ai-sec-card--' + styleName + '">';
                if (sec.heading) {
                    html += '<div class="ai-sec-head">' + formatInlineBold(sec.heading) + '</div>';
                }
                const listTag = (styleName === 'steps' || styleName === 'qa') ? 'ol' : 'ul';
                html += '<' + listTag + ' class="ai-sec-list">';
                sec.items.forEach(function (item) {
                    html += '<li>' + formatInlineBold(item) + '</li>';
                });
                html += '</' + listTag + '></div>';
            });
            html += '</div>';
        }
        if (data.table && Array.isArray(data.table.columns) && Array.isArray(data.table.rows) && data.table.rows.length) {
            html += '<div class="ai-struct-table-wrap">';
            if (data.table.heading) {
                html += '<div class="ai-sec-head">' + formatInlineBold(data.table.heading) + '</div>';
            }
            html += '<div class="ai-table-scroll"><table class="ai-struct-table"><thead><tr>';
            data.table.columns.forEach(function (col) {
                html += '<th>' + escapeHtml(col) + '</th>';
            });
            html += '</tr></thead><tbody>';
            data.table.rows.forEach(function (row) {
                if (!Array.isArray(row)) return;
                html += '<tr>';
                row.forEach(function (cell) {
                    html += '<td>' + formatInlineBold(cell) + '</td>';
                });
                html += '</tr>';
            });
            html += '</tbody></table></div></div>';
        }
        if (data.disclaimer) {
            html += '<div class="ai-struct-disclaimer">' + formatInlineBold(data.disclaimer) + '</div>';
        }
        html += '</div>';
        return html;
    }

    function formatAssistantText(raw) {
        const safe = escapeHtml(raw);
        const lines = safe.split('\n');
        let html = '';
        let inList = false;

        lines.forEach(function (line) {
            const trimmed = line.trim();
            const bolded = trimmed.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
            if (/^---+$/.test(trimmed)) {
                if (inList) { html += '</ul>'; inList = false; }
                html += '<hr class="ai-hr">';
            } else if (/^#{1,4}\s+/.test(trimmed)) {
                if (inList) { html += '</ul>'; inList = false; }
                html += '<div class="ai-sec-head">' + bolded.replace(/^#{1,4}\s+/, '') + '</div>';
            } else if (/^[-*•]\s+/.test(bolded) || /^\d+\.\s+/.test(bolded)) {
                if (!inList) {
                    html += '<ul>';
                    inList = true;
                }
                html += '<li>' + bolded.replace(/^([-*•]|\d+\.)\s+/, '') + '</li>';
            } else {
                if (inList) {
                    html += '</ul>';
                    inList = false;
                }
                if (bolded) {
                    html += '<p>' + bolded + '</p>';
                }
            }
        });
        if (inList) html += '</ul>';
        return html || '<p>' + safe + '</p>';
    }

    global.initAiDoctorChat = function (opts) {
        const chatBox = document.getElementById(opts.messagesId);
        const chatForm = document.getElementById(opts.formId);
        const chatInput = document.getElementById(opts.inputId);
        const chatSend = document.getElementById(opts.sendId);
        const clearBtn = opts.clearId ? document.getElementById(opts.clearId) : null;
        const quickChips = document.querySelectorAll(opts.chipSelector);
        const reportContext = opts.report || null;

        if (!chatBox || !chatForm || !chatInput || !chatSend) return null;

        let chatHistory = [];
        let isSending = false;
        let hasAsked = false;

        function appendMessage(role, content, isError, structured) {
            const msg = document.createElement('div');
            msg.className = 'ai-msg ' + (role === 'user' ? 'ai-msg--user' : isError ? 'ai-msg--error' : 'ai-msg--assistant');

            const roleEl = document.createElement('div');
            roleEl.className = 'ai-msg-role';
            roleEl.textContent = role === 'user' ? 'You' : 'AI Assistant Doctor';

            const bodyEl = document.createElement('div');
            bodyEl.className = 'ai-msg-body';
            if (role === 'user') {
                bodyEl.textContent = content;
            } else if (structured && !isError) {
                msg.classList.add('ai-msg--wide');
                bodyEl.innerHTML = renderStructuredResponse(structured);
            } else {
                bodyEl.innerHTML = formatAssistantText(content);
            }

            msg.appendChild(roleEl);
            msg.appendChild(bodyEl);
            chatBox.appendChild(msg);
            chatBox.scrollTop = chatBox.scrollHeight;
            return msg;
        }

        function showTyping() {
            const typing = document.createElement('div');
            typing.className = 'ai-msg ai-msg--assistant ai-msg--typing';
            typing.innerHTML = '<div class="ai-msg-role">AI Assistant Doctor</div><div class="typing-dots"><span></span><span></span><span></span></div>';
            chatBox.appendChild(typing);
            chatBox.scrollTop = chatBox.scrollHeight;
            return typing;
        }

        async function ask(question) {
            const trimmed = (question || '').trim();
            if (!trimmed || isSending) return;
            isSending = true;
            hasAsked = true;
            chatSend.disabled = true;
            chatInput.disabled = true;

            appendMessage('user', trimmed, false, null);
            const typingEl = showTyping();

            try {
                const res = await fetch('/ai_doctor', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        question: trimmed,
                        history: chatHistory,
                        report: reportContext
                    })
                });
                const payload = await res.json();
                typingEl.remove();

                if (!res.ok || payload.error) {
                    appendMessage('assistant', payload.error || 'Unable to get a response right now.', true, null);
                } else {
                    const reply = payload.answer || '';
                    appendMessage('assistant', reply, false, payload.structured || null);
                    chatHistory.push({ role: 'user', content: trimmed });
                    chatHistory.push({ role: 'assistant', content: reply });
                }
            } catch (err) {
                typingEl.remove();
                appendMessage('assistant', 'Network error while contacting AI Doctor service. Please try again.', true, null);
            } finally {
                isSending = false;
                chatSend.disabled = false;
                chatInput.disabled = false;
                chatInput.focus();
            }
        }

        chatForm.addEventListener('submit', function (e) {
            e.preventDefault();
            const q = chatInput.value;
            chatInput.value = '';
            ask(q);
        });

        quickChips.forEach(function (chip) {
            chip.addEventListener('click', function () {
                ask(chip.dataset.question || chip.textContent);
            });
        });

        if (clearBtn) {
            clearBtn.addEventListener('click', function () {
                chatHistory = [];
                hasAsked = false;
                const first = chatBox.firstElementChild;
                chatBox.innerHTML = '';
                if (first) chatBox.appendChild(first);
            });
        }

        return {
            ask: ask,
            hasAsked: function () { return hasAsked; },
            focus: function () { chatInput.focus(); }
        };
    };
})(window);
