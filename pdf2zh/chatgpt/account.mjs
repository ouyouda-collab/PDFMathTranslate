import { execFile } from 'node:child_process';
import { createCipheriv, createDecipheriv, randomBytes } from 'node:crypto';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { promisify } from 'node:util';
import { createChatGPT } from './sdk.mjs';

// Keychain creates the key once per macOS account. No secret appears in command arguments.
const readKey = `
import Foundation
import Security
let query: [String: Any] = [kSecClass as String: kSecClassGenericPassword,
  kSecAttrService as String: "org.pdfmathtranslate.chatgpt.translation", kSecAttrAccount as String: "encryption-v1"]
func read() -> (OSStatus, CFTypeRef?) {
  var result: CFTypeRef?
  var search = query
  search[kSecReturnData as String] = true
  let status = SecItemCopyMatching(search as CFDictionary, &result)
  return (status, result)
}
var (status, item) = read()
if status == errSecItemNotFound {
  var bytes = [UInt8](repeating: 0, count: 32)
  guard SecRandomCopyBytes(kSecRandomDefault, 32, &bytes) == errSecSuccess else { exit(1) }
  var entry = query
  entry[kSecValueData as String] = Data(bytes)
  entry[kSecAttrAccessible as String] = kSecAttrAccessibleWhenUnlockedThisDeviceOnly
  let added = SecItemAdd(entry as CFDictionary, nil)
  guard added == errSecSuccess || added == errSecDuplicateItem else { exit(1) }
  (status, item) = read()
}
guard status == errSecSuccess, let data = item as? Data, data.count == 32 else { exit(1) }
print(data.base64EncodedString())
`;
let key;
function encryptionKey() {
  return (key ??= promisify(execFile)('/usr/bin/swift', ['-e', readKey], { timeout: 60000 })
    .then(({ stdout }) => Buffer.from(stdout.trim(), 'base64'))
    .catch(() => {
      key = undefined;
      throw new Error('Cannot access the macOS login keychain.');
    }));
}
const chatGPT = createChatGPT({
  appId: 'pdfmathtranslate.translation',
  appName: 'PDFMathTranslate',
  redirectPort: 0,
  sendHostId: true,
  storageDir: join(homedir(), 'Library', 'Application Support', 'PDFMathTranslate', 'ChatGPT Translation'),
  credentialEncryption: {
    id: 'pdfmathtranslate-macos-keychain-aes256gcm-v1',
    isAvailable: () => process.platform === 'darwin',
    async encrypt(text) {
      const iv = randomBytes(12);
      const cipher = createCipheriv('aes-256-gcm', await encryptionKey(), iv);
      const ciphertext = Buffer.concat([cipher.update(text, 'utf8'), cipher.final()]);
      return Buffer.concat([iv, cipher.getAuthTag(), ciphertext]);
    },
    async decrypt(bytes) {
      const decipher = createDecipheriv(
        'aes-256-gcm',
        await encryptionKey(),
        bytes.subarray(0, 12),
      );
      decipher.setAuthTag(bytes.subarray(12, 28));
      return Buffer.concat([decipher.update(bytes.subarray(28)), decipher.final()]).toString(
        'utf8',
      );
    },
  },
});

try {
  const chunks = [];
  for await (const chunk of process.stdin) chunks.push(chunk);
  const {action, model, input} = JSON.parse(Buffer.concat(chunks));
  let result;
  if (action === 'login' || action === 'models') {
    if (action === 'login') await chatGPT.signIn({reconsent: true});
    const session = await chatGPT.getSession();
    if (!session.sharing) throw new Error('请先点击「使用 ChatGPT 登录」并允许 PDFMathTranslate 使用会员额度。');
    result = (await chatGPT.listModels()).map(item => item.slug);
    if (!result.length) throw new Error('此账号尚未提供可用的翻译模型。');
  } else if (action === 'translate') {
    result = (await chatGPT.streamResponse({model, input})).text;
    if (!result?.trim()) throw new Error('ChatGPT 返回了空译文。');
  } else throw new Error('未知操作。');
  console.log(JSON.stringify({result}));
} catch (error) {
  console.log(JSON.stringify({error: error.message, status: error.status}));
  process.exitCode = 1;
}
