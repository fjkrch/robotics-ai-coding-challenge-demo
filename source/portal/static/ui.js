const toggle = document.querySelector('#nav-toggle');
toggle?.addEventListener('click', () => {
  const shown = document.querySelector('#navigation').classList.toggle('shown');
  toggle.setAttribute('aria-expanded', shown);
});

const form = document.querySelector('#submit-work');
const files = [...(form?.querySelectorAll('input[type=file]') || [])];
const message = document.querySelector('#validation');
const meter = document.querySelector('#upload-meter');
const progress = document.querySelector('#upload-progress');
let uploading = false;
const invalidFile = 'The file is empty or exceeds the size limit.';

for (const input of files) {
  input.addEventListener('change', () => {
    const bad = input.files[0] && (input.files[0].size > Number(input.dataset.limit) || input.files[0].size === 0);
    input.setCustomValidity(bad ? invalidFile : '');
    if (!uploading && message) {
      const ready = files.filter(el => el.required).every(el => el.files.length === 1 && el.validity.valid);
      message.textContent = bad ? invalidFile : ready
        ? 'Required files attached. Confirm the submission to continue.' : 'Attach the required files.';
    }
  });
}

if (form && meter && progress && message && typeof XMLHttpRequest !== 'undefined') {
  form.addEventListener('submit', event => {
    event.preventDefault();
    if (uploading) return;
    uploading = true;
    const body = new FormData(form);
    const button = form.querySelector('button.primary');
    if (button) button.disabled = true;
    progress.hidden = false;
    meter.value = 0;
    message.textContent = 'Uploading files…';
    const xhr = new XMLHttpRequest();
    xhr.open('POST', form.action);
    xhr.responseType = 'json';
    xhr.setRequestHeader('Accept', 'application/json');
    xhr.setRequestHeader('X-CSRF-Token', String(body.get('csrf') || ''));
    let lastAnnounced = -1;
    xhr.upload.addEventListener('progress', e => {
      if (!e.lengthComputable) return;
      const percent = Math.floor(100 * e.loaded / e.total);
      meter.value = percent;
      const step = Math.floor(percent / 10);
      if (step !== lastAnnounced) {
        message.textContent = 'Uploading files: ' + percent + '%';
        lastAnnounced = step;
      }
    });
    xhr.upload.addEventListener('load', () => {
      meter.value = 100;
      message.textContent = 'Upload complete. Awaiting the submission receipt.';
    });
    const fail = text => {
      uploading = false;
      if (button) button.disabled = false;
      message.textContent = text;
    };
    xhr.addEventListener('load', () => {
      const x = xhr.response;
      if ((xhr.status === 200 || xhr.status === 201) && x?.receipt && /^T\d{2}-R[12]-\d+$/.test(x.receipt.id)) {
        location.assign('/result/' + encodeURIComponent(x.receipt.id) + '?r=' + encodeURIComponent(x.receipt.round));
      } else {
        fail(typeof x?.error === 'string' ? x.error : 'No receipt was returned. Check submission history before trying again.');
      }
    });
    xhr.addEventListener('error', () => fail('The connection was interrupted. Check submission history before trying again.'));
    xhr.addEventListener('abort', () => fail('Upload cancelled. Check submission history before trying again.'));
    xhr.send(body);
  });
}
