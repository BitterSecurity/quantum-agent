//! Python 3 helpers executed inside the remote sandbox. Inputs are encoded arguments.

pub(super) const LS_SCRIPT: &str = r#"
import base64, json, os, sys
path = base64.b64decode(sys.argv[1]).decode('utf-8')
try:
    with os.scandir(path) as entries:
        for entry in entries:
            try:
                stat = entry.stat(follow_symlinks=False)
                print(json.dumps({'path': os.path.join(path, entry.name), 'is_dir': entry.is_dir(follow_symlinks=False), 'size': stat.st_size, 'modified_at': ''}))
            except OSError:
                print(json.dumps({'path': os.path.join(path, entry.name), 'is_dir': entry.is_dir(follow_symlinks=False), 'size': 0, 'modified_at': ''}))
except FileNotFoundError:
    print(json.dumps({'error': 'path_not_found'}))
except NotADirectoryError:
    print(json.dumps({'error': 'not_a_directory'}))
except PermissionError:
    print(json.dumps({'error': 'permission_denied'}))
"#;

pub(super) const READ_SCRIPT: &str = r#"
import base64, codecs, json, os, stat, sys
path = base64.b64decode(sys.argv[1]).decode('utf-8')
offset = max(0, int(sys.argv[2]))
limit = max(0, int(sys.argv[3]))
force_binary = sys.argv[4] == 'binary'
try:
    st = os.stat(path)
    if not stat.S_ISREG(st.st_mode):
        print(json.dumps({'error': 'not_a_file'})); sys.exit(0)
    if st.st_size == 0:
        print(json.dumps({'encoding': 'utf-8', 'content': 'System reminder: File exists but has empty contents'})); sys.exit(0)
    with open(path, 'rb') as f:
        prefix = f.read(8192)
    is_binary = force_binary
    if not is_binary:
        try:
            codecs.getincrementaldecoder('utf-8')().decode(prefix, final=False)
        except UnicodeDecodeError:
            is_binary = True
    if is_binary:
        if st.st_size > 500 * 1024:
            print(json.dumps({'error': 'Binary file exceeds maximum preview size of 512000 bytes'})); sys.exit(0)
        with open(path, 'rb') as f:
            print(json.dumps({'encoding': 'base64', 'content': base64.b64encode(f.read()).decode('ascii')}))
        sys.exit(0)
    if limit == 0:
        print(json.dumps({'encoding': 'utf-8', 'content': '', 'no_lines_requested': True})); sys.exit(0)
    pieces = []
    length = 0
    seen = 0
    returned = 0
    cap = 500 * 1024
    truncated = False
    at_eof = False
    with open(path, 'r', encoding='utf-8', newline=None) as f:
        for line in f:
            if seen < offset:
                seen += 1
                continue
            if returned >= limit:
                break
            piece = ('' if returned == 0 else '\n') + line.rstrip('\n').rstrip('\r')
            size = len(piece.encode('utf-8'))
            if length + size > cap:
                truncated = True
                break
            pieces.append(piece)
            length += size
            returned += 1
            seen += 1
        else:
            at_eof = True
    if returned == 0 and not truncated:
        print(json.dumps({'error': 'Line offset ' + str(offset) + ' exceeds file length (' + str(seen) + ' lines)'})); sys.exit(0)
    # A second pass is bounded to small files. Large files expose the next
    # offset without rescanning the entire sandbox tree or transferring data.
    total = seen if at_eof else None
    if total is None and st.st_size <= 1024 * 1024:
        with open(path, 'r', encoding='utf-8', errors='surrogateescape', newline=None) as f:
            total = sum(1 for _ in f)
    end = offset + max(returned, 1 if truncated else 0)
    content = ''.join(pieces)
    if truncated:
        content += '\n\n[Output was truncated due to size limits. Continue reading with a larger offset or smaller limit.]'
    print(json.dumps({'encoding': 'utf-8', 'content': content, 'total_lines': total, 'start_line': offset + 1, 'end_line': end, 'next_offset': end if total is None or end < total else None}))
except FileNotFoundError:
    print(json.dumps({'error': 'file_not_found'}))
except PermissionError:
    print(json.dumps({'error': 'permission_denied'}))
"#;

pub(super) const WRITE_PREFLIGHT: &str = r#"
import base64, os, sys
path = base64.b64decode(sys.argv[1]).decode('utf-8')
os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
"#;

pub(super) const DELETE_SCRIPT: &str = r#"
import base64, json, os, shutil, sys
path = base64.b64decode(sys.argv[1]).decode('utf-8')
try:
    if not os.path.lexists(path):
        print(json.dumps({'error': 'not_found'}))
    elif os.path.isdir(path) and not os.path.islink(path):
        shutil.rmtree(path)
        print(json.dumps({'path': path}))
    else:
        os.unlink(path)
        print(json.dumps({'path': path}))
except OSError as error:
    print(json.dumps({'error': str(error)}))
"#;

pub(super) const EDIT_SCRIPT: &str = r#"
import base64, json, os, stat, sys
def dec(arg): return base64.b64decode(arg).decode('utf-8')
path = dec(sys.argv[1])
replace_all = sys.argv[2] == '1'
if sys.argv[3] == 'files':
    old_path, new_path = dec(sys.argv[4]), dec(sys.argv[5])
    try:
        with open(old_path, 'rb') as f: old = f.read().decode('utf-8')
        with open(new_path, 'rb') as f: new = f.read().decode('utf-8')
    except Exception as error:
        print(json.dumps({'error': 'temp_read_failed', 'detail': str(error)})); sys.exit(0)
    finally:
        for temp in (old_path, new_path):
            try: os.unlink(temp)
            except OSError: pass
else:
    old, new = dec(sys.argv[4]), dec(sys.argv[5])
try:
    if not stat.S_ISREG(os.stat(path).st_mode):
        print(json.dumps({'error': 'not_a_file'})); sys.exit(0)
    with open(path, 'rb') as f: raw = f.read()
    try: text = raw.decode('utf-8')
    except UnicodeDecodeError:
        print(json.dumps({'error': 'not_a_text_file'})); sys.exit(0)
    variants = ((old, new), (old.replace('\r\n', '\n').replace('\n', '\r\n'), new.replace('\r\n', '\n').replace('\n', '\r\n')), (old.replace('\r\n', '\n'), new.replace('\r\n', '\n')))
    count = 0
    for candidate_old, candidate_new in variants:
        count = text.count(candidate_old)
        if count:
            old, new = candidate_old, candidate_new
            break
    if count == 0:
        print(json.dumps({'error': 'string_not_found'})); sys.exit(0)
    if count > 1 and not replace_all:
        print(json.dumps({'error': 'multiple_occurrences', 'count': count})); sys.exit(0)
    result = text.replace(old, new) if replace_all else text.replace(old, new, 1)
    with open(path, 'wb') as f: f.write(result.encode('utf-8'))
    print(json.dumps({'count': count}))
except FileNotFoundError:
    print(json.dumps({'error': 'file_not_found'}))
except PermissionError:
    print(json.dumps({'error': 'permission_denied'}))
"#;

pub(super) const CLEANUP_SCRIPT: &str = r#"
import base64, os, sys
for arg in sys.argv[1:]:
    path = base64.b64decode(arg).decode('utf-8')
    try: os.unlink(path)
    except FileNotFoundError: pass
"#;
// Adapted from Deep Agents 0.7.41 sandbox.py glob helper.
pub(super) const GLOB_SCRIPT: &str = r###"
import fnmatch
import os
import json
import base64
import time
import sys

# Decode base64-encoded parameters
path = base64.b64decode(sys.argv[1]).decode('utf-8')
pattern = base64.b64decode(sys.argv[2]).decode('utf-8')

# Bounds on a model-supplied pattern over an untrusted tree. Exceeding any of
# them sets the truncated flag on the result rather than failing. TIME_BUDGET is
# the sandbox-side analogue of _DEFAULT_GLOB_TIMEOUT in filesystem.py and is
# deliberately the same 5s; the outer round-trip is bounded separately by
# ASYNC_GLOB_TIMEOUT. (No backticks: this comment runs through sh.)
MAX_EXPANSIONS = 1000
MAX_MATCHES = 10000
TIME_BUDGET = 5.0


def _find_group_end(pat, start):
    # Index of the '}' closing the group opened at 'start', or -1 if unbalanced.
    depth = 0
    for index in range(start, len(pat)):
        if pat[index] == '{':
            depth += 1
        elif pat[index] == '}':
            depth -= 1
            if depth == 0:
                return index
    return -1


def _split_alternatives(body):
    # Split on top-level commas only, so nested groups survive intact.
    parts = []
    depth = 0
    current = ''
    for ch in body:
        if ch == '{':
            depth += 1
            current += ch
        elif ch == '}':
            depth -= 1
            current += ch
        elif ch == ',' and depth == 0:
            parts.append(current)
            current = ''
        else:
            current += ch
    parts.append(current)
    return parts


def _brace_expand(pat):
    # pattern is model/user supplied, so expansion must be bounded: the full
    # Cartesian product is materialized in memory, and 2**n groups would
    # otherwise hang or OOM the sandbox before the walk starts. Returns None
    # past the budget, mirroring the expansion limit wcmatch enforces in
    # compile_grep_include_glob. Nested groups expand like wcmatch's BRACE.
    start = pat.find('{')
    if start < 0:
        return [pat]
    end = _find_group_end(pat, start)
    if end < 0:
        return [pat]
    prefix, body, suffix = pat[:start], pat[start + 1 : end], pat[end + 1 :]
    parts = _split_alternatives(body)
    if len(parts) < 2:
        # A single-element group is literal, but the rest may still expand.
        tails = _brace_expand(suffix)
        if tails is None:
            return None
        return [prefix + '{' + body + '}' + tail for tail in tails]
    out = []
    for part in parts:
        tails = _brace_expand(part + suffix)
        if tails is None:
            return None
        for tail in tails:
            out.append(prefix + tail)
            if len(out) > MAX_EXPANSIONS:
                return None
    return out


def _normalize_classes(pat):
    # fnmatch reads a leading '^' in a bracket expression as a literal, while
    # wcmatch (and bash/ripgrep) read it as negation. Without this rewrite
    # '[^a]*.py' is inverted on the sandbox: it returns exactly the files the
    # caller meant to exclude.
    out = ''
    index = 0
    while index < len(pat):
        if pat[index] != '[':
            out += pat[index]
            index += 1
            continue
        # Start at index + 2 so a literal ']' first in the set is kept ('[]]').
        close = pat.find(']', index + 2)
        if close < 0:
            out += pat[index:]
            break
        body = pat[index + 1 : close]
        if body.startswith('^'):
            body = '!' + body[1:]
        out += '[' + body + ']'
        index = close + 1
    return out


def _basename_match(name, candidates):
    for candidate in candidates:
        # No DOTMATCH: leading-dot basenames need an explicit leading '.' pattern.
        if name.startswith('.') and not candidate.startswith('.'):
            continue
        # fnmatchcase, not fnmatch: fnmatch applies os.path.normcase, which would
        # make matching case-insensitive on a non-POSIX host. wcmatch is always
        # case-sensitive here.
        if fnmatch.fnmatchcase(name, candidate):
            return True
    return False


def _parts_match(rel_parts, pat_parts):
    # Memoized on (path index, pattern index): '**' otherwise backtracks
    # exponentially, so '**/*/**/*'-shaped patterns hang the sandbox.
    cache = {}

    def match_from(ri, pi):
        key = (ri, pi)
        if key in cache:
            return cache[key]
        result = _compute(ri, pi)
        cache[key] = result
        return result

    def _compute(ri, pi):
        while pi < len(pat_parts):
            if pat_parts[pi] == '**':
                while pi < len(pat_parts) and pat_parts[pi] == '**':
                    pi += 1
                if pi == len(pat_parts):
                    # A slash before a trailing ** requires at least one
                    # descendant; a.py/** must not match the file a.py.
                    return ri < len(rel_parts) and all(not part.startswith('.') for part in rel_parts[ri:])
                while ri <= len(rel_parts):
                    if match_from(ri, pi):
                        return True
                    if ri == len(rel_parts):
                        break
                    # ** without DOTMATCH does not traverse leading-dot segments.
                    if rel_parts[ri].startswith('.'):
                        return False
                    ri += 1
                return False
            if ri >= len(rel_parts):
                return False
            name = rel_parts[ri]
            seg = pat_parts[pi]
            if name.startswith('.') and not seg.startswith('.'):
                return False
            if not fnmatch.fnmatchcase(name, seg):
                return False
            ri += 1
            pi += 1
        return ri == len(rel_parts)

    return match_from(0, 0)


def _path_match(rel, candidates):
    rel_parts = [] if rel in ('', '.') else [seg for seg in rel.split('/') if seg]
    for candidate in candidates:
        relative_candidate = candidate.lstrip('/')
        segments = relative_candidate.split('/')
        # Drop empty segments so 'a//b.py' matches 'a/b.py', as wcmatch does.
        pat_parts = [seg for seg in segments if seg]
        # A trailing slash means directory-only, and only regular files are
        # emitted -- except after '**', which absorbs it.
        if len(segments) > 1 and segments[-1] == '' and (not pat_parts or pat_parts[-1] != '**'):
            continue
        if _parts_match(rel_parts, pat_parts):
            return True
    return False


def _include_match(rel, pat, candidates):
    # Shared backend contract (same idea as compile_grep_include_glob):
    # - no '/' -> basename at any depth (including under hidden dirs)
    # - with '/' -> path-relative, ** supported, leading '/' anchors after lstrip
    if '/' not in pat:
        name = rel.rsplit('/', 1)[-1]
        return _basename_match(name, candidates)
    return _path_match(rel, candidates)


walk_errors = []

# Pseudo-filesystems are effectively infinite and never hold user files. A bare
# pattern is basename-at-any-depth, so a search rooted at '/' would otherwise
# burn the entire time budget in /proc and return an arbitrary prefix.
PRUNE_AT_ROOT = ('proc', 'sys', 'dev')


def _on_walk_error(err):
    # Keep the failing path, not just the exception class: 'PermissionError' x40
    # cannot distinguish one chronically unreadable mount from an unreadable tree.
    walk_errors.append(type(err).__name__ + ':' + str(getattr(err, 'filename', '?')))


def _emit(matches, truncated):
    for item in sorted(matches):
        print(json.dumps({'path': item, 'is_dir': False}))
    if walk_errors:
        print(json.dumps({
            'warning': 'walk_errors',
            'count': len(walk_errors),
            'sample': walk_errors[:5],
        }))
    if truncated:
        print(json.dumps({'warning': 'truncated'}))


matches = []
truncated = False
# Prologue: everything that can fail before any match exists. Kept in its own
# try so its handlers only ever fire when there is genuinely nothing to report --
# a failure raised from inside the walk below must not be reported as an
# inaccessible search root while discarding thousands of good matches.
ready = False
try:
    real_root = os.path.realpath(path)
    # os.path.realpath('/') is '/', so a naive real_root + os.sep is '//', which
    # no absolute path starts with. Normalize, or a search rooted at '/' (the
    # default when no path is passed) silently drops every match.
    root_prefix = real_root if real_root.endswith(os.sep) else real_root + os.sep
    os.chdir(path)
    if any(seg == '..' for seg in pattern.replace(chr(92), '/').split('/')):
        print(json.dumps({'error': 'invalid_pattern'}))
    else:
        expanded = _brace_expand(pattern)
        if expanded is None:
            print(json.dumps({'error': 'pattern_too_broad'}))
        else:
            candidates = [_normalize_classes(item) for item in expanded]
            ready = True
except FileNotFoundError:
    print(json.dumps({'error': 'path_not_found'}))
except NotADirectoryError:
    print(json.dumps({'error': 'not_a_directory'}))
except PermissionError:
    print(json.dumps({'error': 'permission_denied'}))
except Exception as exc:
    # Without this, any other failure reaches stdout as a traceback that the
    # host parser cannot read, and the caller sees a successful empty search.
    # Carry the message, bounded: 'internal_error: KeyError' alone cannot
    # distinguish a pattern-parser bug from a surrogate in a filename.
    print(json.dumps({'error': 'internal_error: ' + type(exc).__name__ + ': ' + str(exc)[:200]}))

if ready:
    deadline = time.monotonic() + TIME_BUDGET
    at_root = real_root == os.sep
    try:
        # os.walk includes hidden directories; matching rules still exclude
        # leading-dot basenames unless the pattern is explicit (no DOTMATCH).
        # onerror is required: os.walk otherwise discards unreadable subtrees
        # silently, shrinking the result set with no signal to the caller.
        for dirpath, dirnames, filenames in os.walk('.', onerror=_on_walk_error):
            if truncated:
                break
            if dirpath == '.' and at_root:
                dirnames[:] = [d for d in dirnames if d not in PRUNE_AT_ROOT]
            if time.monotonic() > deadline:
                truncated = True
                break
            for name in filenames:
                if time.monotonic() > deadline or len(matches) >= MAX_MATCHES:
                    truncated = True
                    break
                full = name if dirpath == '.' else os.path.join(dirpath, name)
                rel = full.replace(chr(92), '/')
                if rel.startswith('./'):
                    rel = rel[2:]
                if not _include_match(rel, pattern, candidates):
                    continue
                candidate = os.path.realpath(full)
                if candidate != real_root and not candidate.startswith(root_prefix):
                    continue
                # Regular files only, mirroring FilesystemBackend.glob's
                # is_file() filter; also drops broken symlinks.
                if not os.path.isfile(candidate):
                    continue
                matches.append(rel)
    except Exception as exc:
        # A failure mid-walk (a symlink racing a deletion, an unreadable entry
        # os.walk raises rather than routing to onerror) must not throw away the
        # matches already found. Record it as a walk error and emit the partial
        # set -- valid but incomplete, which is exactly what 'walk_errors' means.
        walk_errors.append(type(exc).__name__ + ':' + str(exc)[:100])
    _emit(matches, truncated)

"###;

// Adapted from Deep Agents 0.7.41 sandbox.py path-glob grep helper.
pub(super) const GREP_PATH_GLOB_SCRIPT: &str = r###"
import glob, os, base64, sys

search_path = base64.b64decode(sys.argv[1]).decode('utf-8')
glob_pat = base64.b64decode(sys.argv[2]).decode('utf-8')
pattern = base64.b64decode(sys.argv[3]).decode('utf-8')
excluded = set(base64.b64decode(sys.argv[4]).decode('utf-8').split(chr(0))) - {''}
max_count = None if sys.argv[5] == 'none' else int(sys.argv[5])
match_count = 0

# When the search path is a directory, chdir to it so glob patterns
# resolve relative to it. When it is a single file, search it directly
# (glob filtering is irrelevant for a single-file search).
if os.path.isdir(search_path):
    os.chdir(search_path)
    # A leading slash would make glob.glob treat the pattern as an
    # absolute filesystem path, searching outside the search root (e.g.
    # /*.py after chdir('/workspace') would match /top.py on
    # the host, not /workspace/top.py). Strip it so anchored globs
    # stay relative to the search root, matching the FilesystemBackend
    # semantics where slash anchors to the root, not the filesystem.
    rel_glob = glob_pat.lstrip('/')
    if any(seg == '..' for seg in rel_glob.replace(chr(92), '/').split('/')):
        sys.stderr.write('glob contains path traversal\n')
        sys.exit(2)
    real_root = os.path.realpath(search_path)
    rel_files = sorted(glob.glob(rel_glob, recursive=True))
    # Open the glob-relative path (cwd is the search root) but report the
    # path prefixed with the search root, so GrepResult.path matches the
    # root/match form that grep -r emits on the --include route.
    targets = []
    for rel in rel_files:
        if excluded.intersection(rel.replace(chr(92), '/').split('/')[:-1]):
            continue
        real_open = os.path.realpath(rel)
        if real_open != real_root and not real_open.startswith(real_root + os.sep):
            continue
        display_path = os.path.join(search_path, os.path.relpath(real_open, real_root))
        targets.append((real_open, display_path))
else:
    targets = [(search_path, search_path)]

for open_path, display_path in targets:
    try:
        with open(open_path, 'r', encoding='utf-8', errors='ignore') as fh:
            for i, line in enumerate(fh, 1):
                if pattern in line:
                    # GNU grep -HnFZ always terminates each record with a
                    # newline, even when the matched line has none. Strip
                    # the line's own trailing newline and add an explicit
                    # one so records never concatenate when a file's last
                    # line lacks a final newline.
                    sys.stdout.write(display_path + chr(0) + str(i) + ':' + line.rstrip(chr(10)) + chr(10))
                    match_count += 1
                    # Emit one record past the cap (match_count > max_count, not
                    # >=) so the parser can tell 'exactly at the cap' (complete)
                    # from 'capped early' (truncated). Mirrors the head -n
                    # max_count+1 route in _build_grep_cmd.
                    if max_count is not None and match_count > max_count:
                        sys.exit(0)
    except OSError:
        pass
"###;
