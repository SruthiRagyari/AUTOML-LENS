import React from 'react'
import ReactMarkdown from 'react-markdown'
import CodeBlock from './CodeBlock'

/**
 * Renders assistant Markdown safely.
 *
 * In react-markdown v9+, the `inline` prop was removed from `code`, which caused
 * short inline snippets like `Churn` to render as full fenced CodeBlocks.
 * Overriding `pre` handles fenced code blocks cleanly, while `code` always
 * renders inline.
 */
export default function MarkdownMessage({ content }) {
  return (
    <ReactMarkdown
      components={{
        pre({ children }) {
          const child = React.Children.toArray(children)[0]
          if (React.isValidElement(child) && child.props) {
            const className = child.props.className || ''
            const match = /language-([\w-]+)/.exec(className)
            const codeText = String(child.props.children ?? '').replace(/\n$/, '')
            return <CodeBlock code={codeText} language={match ? match[1] : ''} />
          }
          return <pre className="code-content">{children}</pre>
        },
        code({ className, children, ...props }) {
          return (
            <code className={`inline-code${className ? ` ${className}` : ''}`} {...props}>
              {children}
            </code>
          )
        },
        a({ href, children, ...props }) {
          const safeHref = typeof href === 'string' && /^(https?:\/\/|\/)/i.test(href) ? href : undefined
          return (
            <a
              href={safeHref}
              target={safeHref && safeHref.startsWith('http') ? '_blank' : undefined}
              rel={safeHref && safeHref.startsWith('http') ? 'noopener noreferrer' : undefined}
              {...props}
            >
              {children}
            </a>
          )
        },
      }}
    >
      {content || ''}
    </ReactMarkdown>
  )
}
