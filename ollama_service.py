"""Unprivileged client for the installed, root owned Ollama helper."""
import hashlib
import json
import os
from pathlib import Path
import pwd
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'scripts/rethinknav-ollama'
HELPER = Path('/usr/local/sbin/rethinknav-ollama')
UNIT = 'ollama.service'
MODEL = 'qwen3.8:27b'
MARK = '# Managed by ReThinkNav Ollama helper\n'


def command(args, timeout=10):
    return subprocess.check_output(args, text=True, stderr=subprocess.PIPE, timeout=timeout).strip()


def cpu_list(value):
    if not re.fullmatch(r'[0-9]+(?:-[0-9]+)?(?:,[0-9]+(?:-[0-9]+)?)*', value.strip()):
        raise ValueError('Invalid CPU list')
    result = set()
    for item in value.strip().split(','):
        parts = item.split('-')
        if any(int(p) > 65535 for p in parts):
            raise ValueError('CPU number out of range')
        if len(parts) == 1 and parts[0].isdigit():
            result.add(int(parts[0]))
        elif len(parts) == 2 and all(p.isdigit() for p in parts) and int(parts[0]) <= int(parts[1]):
            result.update(range(int(parts[0]), int(parts[1]) + 1))
        else:
            raise ValueError('Invalid CPU list')
    return result


def desired_cpus(setting, online=None):
    if setting != setting.strip():
        raise ValueError('Invalid CPU setting')
    online = online if online is not None else cpu_list(Path('/sys/devices/system/cpu/online').read_text())
    if setting == 'none':
        return None
    target = (online - {1} if 1 in online and len(online) > 1 else online) if setting == 'auto' else cpu_list(setting)
    if not target or not target <= online:
        raise ValueError('Requested CPUs are not online')
    return target


def policy_text(user):
    if not re.fullmatch(r'[a-z_][a-z0-9_-]*', user) or user == 'root':
        raise ValueError('Invalid user')
    return (MARK + user + ' ALL=(root) NOPASSWD: ' +
            str(HELPER) + ' status, ' + str(HELPER) + ' cycle --confirm-exclusive-ollama, ' +
            str(HELPER) + ' unload --confirm-exclusive-ollama\n')


# Copy and verify the reviewed source before executing it from a root owned path.
INSTALL = r'''
set -eu
umask 077
dest=/usr/local/sbin/rethinknav-ollama
tmp=$(/usr/bin/mktemp /usr/local/sbin/.rethinknav-ollama.XXXXXXXX)
trap '/usr/bin/rm -f "$tmp"' EXIT
/usr/bin/install -o root -g root -m 0600 "$1" "$tmp"
actual=$(/usr/bin/sha256sum "$tmp" | /usr/bin/cut -d ' ' -f 1)
[ "$actual" = "$2" ] || { echo 'Helper hash changed' >&2; exit 1; }
if [ -e "$dest" ] || [ -L "$dest" ]; then
    [ ! -L "$dest" ] && [ "$(/usr/bin/stat -c '%u:%a' "$dest")" = '0:755' ] &&
        /usr/bin/cmp -s "$tmp" "$dest" || { echo 'Existing helper differs; review removal first' >&2; exit 1; }
else
    /usr/bin/chmod 0755 "$tmp"
    /usr/bin/mv -T "$tmp" "$dest"
fi
"$dest" setup "$3" "$4" --confirm-exclusive-ollama
'''


def helper(args, timeout=15):
    if not HELPER.exists() or HELPER.is_symlink():
        raise RuntimeError('Root helper is not installed')
    info = HELPER.stat()
    if info.st_uid != 0 or info.st_mode & 0o022:
        raise RuntimeError('Root helper ownership or permissions are unsafe')
    # Ignore cached credentials for every delegated operation.
    return json.loads(command(['sudo', '-n', '-k', '--', str(HELPER)] + args, timeout))


def verify_affinity(setting, state=None):
    target = desired_cpus(setting)
    if target is None:
        return {}
    if state is not None:
        if state.get('setting') != setting or not set(state['effective_cpus']) <= target:
            raise RuntimeError('Ollama affinity does not match requested setting')
        if not state.get('threads') or any(not cpu_list(v) <= target for v in state['threads'].values()):
            raise RuntimeError('Ollama thread affinity does not match')
        return state['threads']
    output = command(['systemctl', 'show', UNIT, '--property=MainPID,ControlGroup,ActiveState'])
    props = dict(line.split('=', 1) for line in output.splitlines() if '=' in line)
    if props.get('ActiveState') != 'active' or props.get('ControlGroup') != '/system.slice/ollama.service':
        raise RuntimeError('Ollama service is not active')
    base = Path('/sys/fs/cgroup' + props['ControlGroup'])
    if not cpu_list((base / 'cpuset.cpus.effective').read_text()) <= target:
        raise RuntimeError('Ollama cgroup allows unexpected CPUs')
    observed = {}
    for file in base.rglob('cgroup.procs'):
        for pid in file.read_text().split():
            try:
                tasks = list(Path('/proc/{}/task'.format(pid)).iterdir())
            except FileNotFoundError:
                continue
            for task in tasks:
                try:
                    status = (task / 'status').read_text()
                except FileNotFoundError:
                    continue
                match = re.search(r'^Cpus_allowed_list:\s*(.+)$', status, re.M)
                if not match or not cpu_list(match.group(1)) <= target:
                    raise RuntimeError('Ollama thread affinity mismatch: ' + task.name)
                observed[task.name] = match.group(1)
    if props.get('MainPID') not in observed:
        raise RuntimeError('Ollama threads unavailable')
    return observed


def ensure_initialized(setting, confirmed, initialize=True):
    if os.geteuid() == 0:
        raise RuntimeError('Run the scheduler as a normal user')
    desired_cpus(setting)
    if not confirmed:
        raise RuntimeError('Explicit --confirm-exclusive-ollama is required')
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    if HELPER.exists():
        if HELPER.is_symlink() or HELPER.stat().st_uid != 0 or HELPER.stat().st_mode & 0o022:
            raise RuntimeError('Unsafe installed helper')
        if hashlib.sha256(HELPER.read_bytes()).hexdigest() != digest:
            raise RuntimeError('Installed helper differs; remove the old authorization first')
        try:
            state = helper(['status'])
            if state.get('active_clients') or any(m != MODEL for m in state.get('models', [])):
                raise RuntimeError('Ollama has active clients or other models')
            if state['setting'] == setting:
                verify_affinity(setting, state)
                return state
        except subprocess.CalledProcessError as exc:
            if 'sudo:' not in (exc.stderr or ''):
                raise RuntimeError('Ollama helper status failed: ' + (exc.stderr or str(exc))) from exc
    if not initialize:
        raise RuntimeError('Ollama authorization or configuration is missing')
    user = pwd.getpwuid(os.getuid()).pw_name
    policy = policy_text(user)
    print('Setup installs a root owned helper at {} (SHA256 {}).'.format(HELPER, digest))
    print('It may restart ollama.service and set CPU affinity to {}.'.format(
        'online CPUs except 1 when available' if setting == 'auto' else
        'the original settings' if setting == 'none' else setting))
    print('Managed affinity file: /etc/systemd/system/ollama.service.d/90-rethinknav-affinity.conf')
    print('Proposed /etc/sudoers.d/rethinknav-ollama-{}:\n{}'.format(user, policy))
    print('Restore with: sudo {} remove {} --confirm-exclusive-ollama'.format(HELPER, user))
    if not sys.stdin.isatty():
        raise RuntimeError('Interactive terminal required for initialization')
    if input('Confirm exclusive use and installation by typing INSTALL: ').strip() != 'INSTALL':
        raise RuntimeError('Initialization declined')
    subprocess.run(['sudo', '--', '/bin/sh', '-c', INSTALL, 'rethinknav-install',
                    str(SOURCE), digest, user, setting], check=True)
    state = helper(['status'])
    if state.get('setting') != setting:
        raise RuntimeError('Ollama setup did not apply requested configuration')
    if state.get('active_clients') or any(m != MODEL for m in state.get('models', [])):
        raise RuntimeError('Ollama has active clients or other models')
    verify_affinity(setting, state)
    return state


def cycle(setting, restart, record):
    args = ['cycle' if restart else 'unload', '--confirm-exclusive-ollama']
    try:
        result = helper(args, timeout=200)
        verify_affinity(setting, result['after'])
        for phase in ('before', 'after_unload', 'after'):
            record(phase, result[phase])
    except Exception as exc:
        record('lifecycle_failed', {'error': str(exc), 'details': getattr(exc, 'stderr', None)})
        raise


def verify_ready(setting):
    state = helper(['status'])
    if state['setting'] != setting:
        raise RuntimeError('Ollama configuration changed')
    if state.get('active_clients') or any(m != MODEL for m in state.get('models', [])):
        raise RuntimeError('Ollama has active clients or other models')
    verify_affinity(setting, state)
    return state
