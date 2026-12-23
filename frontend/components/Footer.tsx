'use client'

import { motion } from 'framer-motion'
import { Brain, Github, Linkedin, BookOpen, Code } from 'lucide-react'

const REPO_URL = 'https://github.com/cdtalley/Fall-Detection---Computer-Vision'
const LINKEDIN_URL = 'https://www.linkedin.com/in/drake-talley'
const LICENSE_URL = `${REPO_URL}/blob/main/LICENSE`
const ISSUES_URL = `${REPO_URL}/issues`

export default function Footer() {
  const sections = [
    {
      title: 'Project',
      items: [
        { label: 'GitHub Repository', href: REPO_URL, icon: Github },
        { label: 'README', href: `${REPO_URL}#readme`, icon: BookOpen },
        { label: 'Open an Issue', href: ISSUES_URL, icon: Code },
        { label: 'License (MIT)', href: LICENSE_URL, icon: BookOpen },
      ]
    },
    {
      title: 'Technology',
      items: [
        { label: 'Computer Vision', href: `${REPO_URL}#technical-stack`, icon: Brain },
        { label: 'Machine Learning', href: `${REPO_URL}#technical-stack`, icon: Brain },
        { label: 'Privacy Design', href: `${REPO_URL}#key-features`, icon: Brain },
        { label: 'Real-time Processing', href: `${REPO_URL}#system-architecture`, icon: Brain },
      ]
    },
    {
      title: 'Connect',
      items: [
        { label: 'LinkedIn', href: LINKEDIN_URL, icon: Linkedin },
        { label: 'GitHub Profile', href: 'https://github.com/cdtalley', icon: Github },
      ]
    }
  ]

  return (
    <footer className="bg-dark-900 border-t border-dark-700">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-12">
        <div className="grid md:grid-cols-2 lg:grid-cols-4 gap-8 mb-8">
          <div className="lg:col-span-1">
            <motion.div
              initial={{ opacity: 0, y: 20 }}
              whileInView={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.6 }}
              viewport={{ once: true }}
              className="flex items-center space-x-2 mb-4"
            >
              <Brain className="w-8 h-8 text-primary-500" />
              <span className="text-xl font-bold gradient-text">Privacy-Preserving Fall Detection</span>
            </motion.div>
            <p className="text-dark-300 mb-4 leading-relaxed">
              Pose-estimation fall-risk pipeline with privacy-first skeleton views,
              ML classification helpers, and live monitoring demos.
            </p>
            <div className="flex space-x-4">
              <motion.a
                whileHover={{ scale: 1.1 }}
                whileTap={{ scale: 0.9 }}
                href={REPO_URL}
                target="_blank"
                rel="noopener noreferrer"
                className="p-2 bg-dark-700 rounded-lg hover:bg-primary-500/20 transition-colors duration-200"
                aria-label="GitHub repository"
              >
                <Github className="w-5 h-5 text-dark-300 hover:text-primary-400" />
              </motion.a>
              <motion.a
                whileHover={{ scale: 1.1 }}
                whileTap={{ scale: 0.9 }}
                href={LINKEDIN_URL}
                target="_blank"
                rel="noopener noreferrer"
                className="p-2 bg-dark-700 rounded-lg hover:bg-primary-500/20 transition-colors duration-200"
                aria-label="LinkedIn profile"
              >
                <Linkedin className="w-5 h-5 text-dark-300 hover:text-primary-400" />
              </motion.a>
            </div>
          </div>

          {sections.map((section, sectionIndex) => (
            <motion.div
              key={section.title}
              initial={{ opacity: 0, y: 20 }}
              whileInView={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.6, delay: sectionIndex * 0.1 }}
              viewport={{ once: true }}
            >
              <h3 className="text-lg font-semibold text-white mb-4">{section.title}</h3>
              <ul className="space-y-3">
                {section.items.map((item, itemIndex) => (
                  <motion.li
                    key={item.label}
                    initial={{ opacity: 0, x: -10 }}
                    whileInView={{ opacity: 1, x: 0 }}
                    transition={{ duration: 0.4, delay: (sectionIndex * 0.1) + (itemIndex * 0.05) }}
                    viewport={{ once: true }}
                  >
                    <a
                      href={item.href}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="flex items-center space-x-2 text-dark-300 hover:text-primary-400 transition-colors duration-200"
                    >
                      {item.icon && <item.icon className="w-4 h-4" />}
                      <span>{item.label}</span>
                    </a>
                  </motion.li>
                ))}
              </ul>
            </motion.div>
          ))}
        </div>

        <motion.div
          initial={{ opacity: 0 }}
          whileInView={{ opacity: 1 }}
          transition={{ duration: 0.6 }}
          viewport={{ once: true }}
          className="pt-8 border-t border-dark-700"
        >
          <div className="flex flex-col md:flex-row justify-between items-center">
            <div className="text-dark-400 text-sm mb-4 md:mb-0">
              © 2024 Drake Talley. Open source under the MIT License.
            </div>
            <div className="flex space-x-6 text-sm">
              <a
                href={LICENSE_URL}
                target="_blank"
                rel="noopener noreferrer"
                className="text-dark-400 hover:text-primary-400 transition-colors duration-200"
              >
                License
              </a>
              <a
                href={ISSUES_URL}
                target="_blank"
                rel="noopener noreferrer"
                className="text-dark-400 hover:text-primary-400 transition-colors duration-200"
              >
                Issues
              </a>
            </div>
          </div>
        </motion.div>
      </div>
    </footer>
  )
}
